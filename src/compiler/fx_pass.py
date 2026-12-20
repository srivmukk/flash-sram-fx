import torch
import torch.nn as nn
import torch.fx as fx


class FusedRMSNormSiLUModule(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.is_contiguous() and x.dtype == torch.float16:
            from src.kernels.fused_rmsnorm_silu import fused_rmsnorm_silu
            return fused_rmsnorm_silu(x, self.weight, self.eps)
        # Safe eager fallback for CPU or unsupported dtypes
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        normed = x * rms * self.weight
        return torch.nn.functional.silu(normed)


def apply_fusion_pass(model: nn.Module) -> fx.GraphModule:
    """Traces a model and fuses sequential RMSNorm + SiLU modules into a single Triton node."""
    traced = fx.symbolic_trace(model)
    modules = dict(traced.named_modules())

    for node in list(traced.graph.nodes):
        if node.op == "call_module" and isinstance(modules[node.target], nn.SiLU):
            prev_node = node.args[0]
            if prev_node.op == "call_module" and hasattr(modules[prev_node.target], "eps"):
                norm_mod = modules[prev_node.target]
                fused_name = f"{prev_node.target}_fused_silu"
                traced.add_submodule(fused_name, FusedRMSNormSiLUModule(norm_mod.weight, norm_mod.eps))

                with traced.graph.inserting_after(node):
                    new_node = traced.graph.call_module(fused_name, args=prev_node.args)
                    node.replace_all_uses_with(new_node)

                traced.graph.erase_node(node)
                traced.graph.erase_node(prev_node)

    traced.graph.lint()
    traced.recompile()
    return traced
