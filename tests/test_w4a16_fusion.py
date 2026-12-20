import pytest
import torch


def reference_dequant_gemv(
    x: torch.Tensor, packed_w: torch.Tensor, scales: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    low = (packed_w & 0x0F).to(torch.int8) - 8
    high = ((packed_w >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.stack([low, high], dim=-1).view(packed_w.shape[0], -1).half()
    scales_expanded = scales.repeat_interleave(group_size, dim=1)
    w_dequant = unpacked * scales_expanded
    return torch.nn.functional.linear(x, w_dequant)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_w4a16_bit_packing_and_gemv_parity():
    from src.kernels.w4a16_gemv import pack_int4_weights, w4a16_gemv

    torch.manual_seed(7)
    N, K = 2048, 4096
    x = torch.randn(1, K, device="cuda", dtype=torch.float16)
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.1

    packed_w, scales = pack_int4_weights(w, group_size=128)
    assert packed_w.shape == (N, K // 2)
    assert packed_w.dtype == torch.uint8

    ref_out = reference_dequant_gemv(x, packed_w, scales, group_size=128)
    triton_out = w4a16_gemv(x, packed_w, scales, group_size=128)

    torch.testing.assert_close(triton_out, ref_out, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_w4a16_gemv_beats_fp16_bandwidth_bound():
    from src.bench.roofline import benchmark_cuda_op
    from src.kernels.w4a16_gemv import pack_int4_weights, w4a16_gemv

    N, K = 4096, 4096
    x = torch.randn(1, K, device="cuda", dtype=torch.float16)
    w = torch.randn(N, K, device="cuda", dtype=torch.float16)
    packed_w, scales = pack_int4_weights(w, group_size=128)

    fp16_ms = benchmark_cuda_op(lambda: torch.nn.functional.linear(x, w))
    w4a16_ms = benchmark_cuda_op(lambda: w4a16_gemv(x, packed_w, scales, group_size=128))

    assert w4a16_ms < fp16_ms, (
        f"W4A16 GEMV ({w4a16_ms:.3f}ms) did not beat FP16 Linear ({fp16_ms:.3f}ms)"
    )
