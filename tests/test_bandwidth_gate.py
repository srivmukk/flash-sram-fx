import pytest
import torch
from tests.test_kernel_parity import eager_reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_triton_beats_eager_bandwidth():
    from src.kernels.fused_rmsnorm_silu import fused_rmsnorm_silu

    x = torch.randn(32, 512, 4096, device="cuda", dtype=torch.float16)
    w = torch.randn(4096, device="cuda", dtype=torch.float16)

    # Warmup
    for _ in range(10):
        _ = eager_reference(x, w)
        _ = fused_rmsnorm_silu(x, w)
    torch.cuda.synchronize()

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Time Eager
    start.record()
    for _ in range(50):
        _ = eager_reference(x, w)
    end.record()
    torch.cuda.synchronize()
    eager_ms = start.elapsed_time(end) / 50.0

    # Time Triton
    start.record()
    for _ in range(50):
        _ = fused_rmsnorm_silu(x, w)
    end.record()
    torch.cuda.synchronize()
    triton_ms = start.elapsed_time(end) / 50.0

    # 1 read of X + 1 write of Y (2 bytes per FP16 element)
    bytes_moved = 2 * x.numel() * 2
    triton_gbps = (bytes_moved / (triton_ms * 1e-3)) / 1e9

    assert triton_ms < eager_ms, f"Triton ({triton_ms:.3f}ms) slower than Eager ({eager_ms:.3f}ms)"
    assert triton_gbps > 120.0, f"Effective bandwidth too low on T4: {triton_gbps:.1f} GB/s"
