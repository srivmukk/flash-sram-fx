%%writefile src/compiler/fx_pass.py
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


class RMSNormLeafTracer(fx.Tracer):
    """Treats custom RMSNorm modules (having .eps and .weight) as atomic leaf nodes."""
    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if hasattr(m, "eps") and hasattr(m, "weight") and not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def apply_fusion_pass(model: nn.Module) -> fx.GraphModule:
    """Traces a model and fuses sequential RMSNorm + SiLU modules into a single Triton node."""
    tracer = RMSNormLeafTracer()
    graph = tracer.trace(model)
    traced = fx.GraphModule(model, graph)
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