import torch
import torch.nn as nn
from src.compiler.fx_pass import apply_fusion_pass


class SimpleRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, dim: int = 1024):
        super().__init__()
        self.norm = SimpleRMSNorm(dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


def test_fx_pass_fuses_nodes_and_preserves_cpu_fallback():
    model = Block(1024)
    fused_model = apply_fusion_pass(model)

    # Verify SiLU node was fused away in the FX graph
    node_targets = [str(n.target) for n in fused_model.graph.nodes if n.op == "call_module"]
    assert len(node_targets) == 1 and "fused_silu" in node_targets[0]

    # Verify CPU fallback executes cleanly
    x_cpu = torch.randn(4, 64, 1024, dtype=torch.float16)
    torch.testing.assert_close(fused_model(x_cpu), model(x_cpu), rtol=1e-2, atol=1e-2)
