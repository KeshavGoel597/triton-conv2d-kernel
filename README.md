# 🔥 Triton 2D Convolution Kernel

GPU-accelerated 2D convolution using [OpenAI Triton](https://github.com/openai/triton) — a Python-based GPU programming language with automatic low-level optimizations. Implements block-based vectorized processing with masked memory access for CNN convolution layers.

## Overview

This project implements a Triton kernel for 2D convolution, demonstrating the block-based programming model as an alternative to hand-written CUDA. Key design choices:

- **Block-Based Processing** — each program instance processes `BLOCK_SIZE=256` spatial output positions for one output channel
- **1D Grid Layout** — simplified grid with flat spatial indexing, decomposed to 2D coordinates inside the kernel
- **Masked Vectorized Loads/Stores** — handles boundary conditions without conditional branches
- **Scalar Filter Broadcast** — filter weights loaded once per position and broadcast across the vector

## Benchmark Results

Tested on NVIDIA GPU (Google Colab) with real CNN architecture configurations:

| Layer | C_in | H×W | C_out | K | Stride | Kernel Time | GFLOPS | Status |
|-------|------|-----|-------|---|--------|-------------|--------|--------|
| AlexNet Conv1 | 3 | 224×224 | 64 | 11 | 4 | 1.234 ms | 113.90 | ✅ PASS |
| ResNet Conv2 | 64 | 56×56 | 64 | 3 | 1 | 0.914 ms | 252.84 | ✅ PASS |
| VGG Conv3 | 128 | 56×56 | 256 | 3 | 1 | 5.786 ms | 319.68 | ✅ PASS |

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run all test cases
python conv2d_triton.py
```

### Prerequisites

- Python 3.8+
- PyTorch (with CUDA support)
- Triton (`pip install triton`)
- NVIDIA GPU

## Project Structure

```
├── conv2d_triton.py    # Triton kernel + launcher + test harness
├── requirements.txt    # Python dependencies (torch, triton)
└── TRITON_REPORT.md    # Detailed implementation report
```

## Kernel Design

### Grid Organization
```python
grid = (C_out * num_spatial_blocks,)  # 1D grid
# Each program:
#   oc = pid // num_spatial_blocks        → output channel
#   spatial_block_id = pid % num_spatial  → which 256-element chunk
```

### Algorithm
```python
@triton.jit
def conv2d_kernel(..., BLOCK_SIZE: tl.constexpr):
    # 1. Derive output channel and spatial block from program ID
    # 2. Convert flat indices → (oh, ow) coordinates
    # 3. Create boundary mask: spatial_offsets < H_out * W_out
    # 4. Initialize accumulator with bias[oc]
    # 5. Triple loop: ic × kh × kw
    #    - Vectorized load from input (BLOCK_SIZE elements, masked)
    #    - Scalar load from filter (broadcast)
    #    - acc += input_val * filter_val
    # 6. Masked store to output
```

### Key Triton Features Used

| Feature | Purpose |
|---------|---------|
| `tl.program_id(axis=0)` | Unique program identifier |
| `tl.arange(0, BLOCK_SIZE)` | Index vector for block processing |
| `tl.load(..., mask=..., other=0.0)` | Masked vectorized loads |
| `tl.store(..., mask=...)` | Masked vectorized stores |
| `tl.cdiv(a, b)` | Ceiling division for block count |
| `tl.constexpr` | Compile-time constant for optimization |

## Triton vs CUDA Comparison

| Aspect | CUDA | Triton |
|--------|------|--------|
| Language | C/C++ | Python |
| Abstraction | Thread-level | Block-level |
| Memory management | Manual | Automatic |
| Optimization | Hand-tuned | Compiler-driven |
| Debugging | Complex (device code) | Python-native |
| Performance | Highest ceiling | Competitive, less effort |

## Verification

Results validated against PyTorch's `F.conv2d` with tolerance `atol=1e-2`. All three CNN configurations pass verification.

## License

Academic project — IIIT Hyderabad, Software Systems for Programmers (SPP), Spring 2026.
