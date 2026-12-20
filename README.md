# triton-fused-ops

A lightweight ML systems & compiler engineering repository implementing custom **OpenAI Triton** GPU kernels, a **PyTorch FX** graph-rewrite fusion pass, **W4A16 (4-bit packed weight, FP16 activation)** register-level dequantization GEMV, and an automated **Roofline & Latency Profiler** designed to run cleanly on **Google Colab's free T4 GPU**.

## Architecture

```text
triton-fused-ops/
├── pyproject.toml
├── Makefile
├── notebooks/
│   └── colab_runner.ipynb        # Zero-setup Google Colab T4 GPU runner
├── src/
│   ├── kernels/
│   │   ├── fused_rmsnorm_silu.py # SRAM-tiled RMSNorm + SiLU fusion kernel
│   │   └── w4a16_gemv.py         # Bit-packed INT4 weight unpacking + dequant + GEMV
│   ├── compiler/
│   │   └── fx_pass.py            # PyTorch FX subgraph pattern matcher & lowering pass
│   └── bench/
│       └── roofline.py           # Effective HBM GB/s & latency profiler (T4 320 GB/s peak)
└── tests/
    ├── test_kernel_parity.py     # Non-power-of-two masking & FP16 numerical parity
    ├── test_compiler_pass.py     # FX graph node fusion & CPU fallback verification
    ├── test_bandwidth_gate.py    # Effective memory bandwidth regression gate
    └── test_w4a16_fusion.py      # INT4 bit-packing & W4A16 GEMV parity/latency tests
```

## Engineering Trade-Offs

1. **SRAM Kernel Fusion (`fused_rmsnorm_silu.py`):** Unfused `RMSNorm -> SiLU` incurs redundant HBM reads/writes for normalized intermediates. Fusing both stages inside a single Triton kernel keeps intermediate activations in on-chip SRAM while accumulating variance in `FP32` to avoid `FP16` overflow/underflow.
2. **Register-Level W4A16 Dequantization (`w4a16_gemv.py`):** Single-token LLM generation (`M=1`) is strictly memory-bandwidth bound. Packing two `INT4` weights per `uint8` byte and unpacking/rescaling in registers cuts HBM weight traffic by ~4x without materializing an `FP16` weight matrix in global memory.
3. **FX Compiler Pass with Safe Fallback (`fx_pass.py`):** Pattern-matches sequential `RMSNorm + SiLU` modules in a `torch.fx.GraphModule` and lowers them to the custom Triton kernel on contiguous CUDA `FP16` tensors while preserving an eager fallback for CPU execution or unsupported dtypes.

## Quickstart (Google Colab T4 GPU)

1. Open **Runtime -> Change runtime type -> T4 GPU**.
2. Clone your repo and run the test & benchmark suite:

```bash
git clone https://github.com/<your-username>/triton-fused-ops.git
cd triton-fused-ops
pip install -e ".[dev]"
pytest -v
python -m src.bench.roofline
```
