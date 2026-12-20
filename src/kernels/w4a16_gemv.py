import torch
import triton
import triton.language as tl


def pack_int4_weights(weight_fp16: torch.Tensor, group_size: int = 128):
    """Quantizes [N, K] FP16 weights to group-wise INT4 and packs 2 values per uint8."""
    assert weight_fp16.ndim == 2
    N, K = weight_fp16.shape
    assert K % group_size == 0 and K % 2 == 0

    w_grouped = weight_fp16.view(N, K // group_size, group_size).float()
    max_val = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scales = (max_val / 7.0).half().squeeze(-1)  # [N, K // group_size]

    q_int = torch.round(w_grouped / scales.unsqueeze(-1).float()).clamp(-8, 7).to(torch.int8)
    q_unsigned = (q_int + 8).to(torch.uint8).view(N, K)  # Shift [-8, 7] -> [0, 15]

    # Pack even indices into low nibble (bits 0..3) and odd indices into high nibble (bits 4..7)
    low_nibble = q_unsigned[:, 0::2]
    high_nibble = q_unsigned[:, 1::2] << 4
    packed_w = (low_nibble | high_nibble).contiguous()  # [N, K // 2]
    return packed_w, scales.contiguous()


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_K": 256}, num_warps=4),
        triton.Config({"BLOCK_K": 512}, num_warps=8),
    ],
    key=["K"],
)
@triton.jit
def _w4a16_gemv_kernel(
    X_ptr,          # [1, K] FP16 activation vector
    W_packed_ptr,   # [N, K // 2] uint8 packed INT4 weights
    Scales_ptr,     # [N, K // group_size] FP16 scales
    Y_ptr,          # [1, N] FP16 output
    N,
    K,
    group_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row_idx = tl.program_id(0)
    if row_idx >= N:
        return

    acc = tl.zeros([BLOCK_K // 2], dtype=tl.float32)
    half_K = K // 2
    HALF_BLOCK: tl.constexpr = BLOCK_K // 2
    num_groups_per_row = K // group_size

    w_row_ptr = W_packed_ptr + row_idx * half_K
    s_row_ptr = Scales_ptr + row_idx * num_groups_per_row

    for k_half_offset in range(0, half_K, HALF_BLOCK):
        packed_cols = k_half_offset + tl.arange(0, HALF_BLOCK)
        mask = packed_cols < half_K

        # Load packed uint8 weights (each byte holds 2 INT4 values)
        packed_byte = tl.load(w_row_ptr + packed_cols, mask=mask, other=0)

        # Unpack low and high 4-bit nibbles in registers and unshift [-8, 7]
        w_low = ((packed_byte & 0x0F).to(tl.int8) - 8).to(tl.float32)
        w_high = (((packed_byte >> 4) & 0x0F).to(tl.int8) - 8).to(tl.float32)

        # Load group scales corresponding to the unpacked columns
        orig_col_even = packed_cols * 2
        group_idx = orig_col_even // group_size
        scale = tl.load(s_row_ptr + group_idx, mask=mask, other=0.0).to(tl.float32)

        # Dequantize in SRAM registers
        w_dequant_even = w_low * scale
        w_dequant_odd = w_high * scale

        # Load matching even and odd FP16 activations
        x_even = tl.load(X_ptr + orig_col_even, mask=mask, other=0.0).to(tl.float32)
        x_odd = tl.load(X_ptr + orig_col_even + 1, mask=mask, other=0.0).to(tl.float32)

        acc += (w_dequant_even * x_even) + (w_dequant_odd * x_odd)

    out_val = tl.sum(acc, axis=0).to(tl.float16)
    tl.store(Y_ptr + row_idx, out_val)


def w4a16_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    assert x.is_cuda and packed_w.is_cuda and scales.is_cuda
    assert x.shape[0] == 1, "GEMV kernel expects single-token batch size M=1"
    N, half_K = packed_w.shape
    K = half_K * 2
    assert x.shape[1] == K

    y = torch.empty((1, N), device=x.device, dtype=torch.float16)
    grid = (N,)
    _w4a16_gemv_kernel[grid](x, packed_w, scales, y, N, K, group_size=group_size)
    return y
