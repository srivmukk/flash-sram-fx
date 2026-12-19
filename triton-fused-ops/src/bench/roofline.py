import matplotlib.pyplot as plt
import torch
from src.kernels.fused_rmsnorm_silu import fused_rmsnorm_silu
from src.kernels.w4a16_gemv import pack_int4_weights, w4a16_gemv


def benchmark_cuda_op(fn, warmup: int = 15, iters: int = 100) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def generate_roofline_charts(output_path: str = "roofline_results.png"):
    assert torch.cuda.is_available(), "Run on Colab T4 GPU to generate hardware benchmarks"
    hidden_dim = 4096
    seq_lengths = [128, 256, 512, 1024, 2048, 4096]
    eager_bw, triton_bw = [], []
    eager_ms_list, triton_ms_list = [], []

    w_norm = torch.randn(hidden_dim, device="cuda", dtype=torch.float16)

    for seq_len in seq_lengths:
        x = torch.randn(1, seq_len, hidden_dim, device="cuda", dtype=torch.float16)

        def eager_fn():
            x_fp32 = x.float()
            rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + 1e-6)
            return torch.nn.functional.silu(x_fp32 * rms * w_norm.float()).half()

        e_ms = benchmark_cuda_op(eager_fn)
        t_ms = benchmark_cuda_op(lambda: fused_rmsnorm_silu(x, w_norm))

        # Effective HBM bytes moved: 1 read (X) + 1 write (Y) in FP16 (2 bytes)
        bytes_moved = 2 * x.numel() * 2
        eager_bw.append((bytes_moved / (e_ms * 1e-3)) / 1e9)
        triton_bw.append((bytes_moved / (t_ms * 1e-3)) / 1e9)
        eager_ms_list.append(e_ms)
        triton_ms_list.append(t_ms)

    # Also measure W4A16 GEMV vs FP16 Linear (4096 x 4096)
    x_tok = torch.randn(1, 4096, device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    w_packed, scales = pack_int4_weights(w_fp16, group_size=128)

    fp16_gemv_ms = benchmark_cuda_op(lambda: torch.nn.functional.linear(x_tok, w_fp16))
    w4a16_gemv_ms = benchmark_cuda_op(lambda: w4a16_gemv(x_tok, w_packed, scales, group_size=128))

    # Plot 2-panel engineering figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Panel 1: Effective HBM Bandwidth vs T4 Roofline
    ax1.plot(seq_lengths, triton_bw, marker="o", linewidth=2, label="Triton Fused RMSNorm+SiLU")
    ax1.plot(seq_lengths, eager_bw, marker="s", linestyle="--", label="PyTorch Eager (Unfused)")
    ax1.axhline(320.0, color="red", linestyle=":", label="NVIDIA T4 Theoretical HBM Peak (320 GB/s)")
    ax1.set_title("Effective Memory Bandwidth vs. Sequence Length")
    ax1.set_xlabel("Sequence Length (Hidden Dim = 4096)")
    ax1.set_ylabel("Effective Bandwidth (GB/s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: Latency Comparison (Sequence Scaling + W4A16 GEMV)
    ax2.plot(seq_lengths, eager_ms_list, marker="s", linestyle="--", label="Eager RMSNorm+SiLU (ms)")
    ax2.plot(seq_lengths, triton_ms_list, marker="o", linewidth=2, label="Triton Fused RMSNorm+SiLU (ms)")
    ax2.set_title(
        f"Kernel Latency | W4A16 GEMV (4096²): {w4a16_gemv_ms:.3f}ms vs FP16: {fp16_gemv_ms:.3f}ms"
    )
    ax2.set_xlabel("Sequence Length")
    ax2.set_ylabel("Latency (ms)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved roofline chart to {output_path}")


if __name__ == "__main__":
    generate_roofline_charts()
