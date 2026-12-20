import pytest
import torch


def eager_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_fp32 = x.float()
    rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)
    normed = x_fp32 * rms * weight.float()
    return torch.nn.functional.silu(normed).half()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (e.g., Colab T4)")
@pytest.mark.parametrize("shape", [(8, 128, 768), (16, 256, 3072), (4, 512, 5120)])
def test_triton_kernel_numerical_parity(shape):
    from src.kernels.fused_rmsnorm_silu import fused_rmsnorm_silu

    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=torch.float16)
    w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)

    ref_out = eager_reference(x, w)
    triton_out = fused_rmsnorm_silu(x, w)

    torch.testing.assert_close(triton_out, ref_out, rtol=1e-2, atol=1e-2)
