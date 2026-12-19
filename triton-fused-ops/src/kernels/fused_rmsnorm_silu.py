import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
    ],
    key=["n_cols"],
)
@triton.jit
def _fused_rmsnorm_silu_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    X_row_ptr = X_ptr + row_idx * stride_x_row
    Y_row_ptr = Y_ptr + row_idx * stride_y_row

    # Pass 1: Compute variance in FP32 to prevent overflow/underflow on FP16 inputs
    sq_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        cols = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(X_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sq_sum += x * x

    rstd = tl.rsqrt(tl.sum(sq_sum, axis=0) / n_cols + eps)

    # Pass 2: Normalize, apply affine weight, and fuse SiLU(z) = z * sigmoid(z) in SRAM
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        cols = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(X_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        normed = x * rstd * w
        silu_out = normed * tl.sigmoid(normed)
        tl.store(Y_row_ptr + cols, silu_out.to(tl.float16), mask=mask)


def fused_rmsnorm_silu(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.is_cuda and weight.is_cuda, "Inputs must reside on CUDA device"
    assert x.is_contiguous(), "Input tensor must be contiguous in memory"
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    n_rows, n_cols = x_2d.shape

    y = torch.empty_like(x_2d)
    grid = (n_rows,)
    _fused_rmsnorm_silu_kernel[grid](
        x_2d, weight, y, x_2d.stride(0), y.stride(0), n_cols, eps
    )
    return y.view(*orig_shape)
