# KESHAV GOEL
# 2024101051

# Triton Implementation Report

## Overview
This report documents the implementation of a 2D convolution kernel using Triton, a Python-based GPU programming language that enables high-performance kernel development with automatic optimizations.

## Task Description
Implement the `conv2d_kernel` function in `triton/conv2d_triton.py` that performs 2D convolution using Triton's block-based programming model.

### Input Specifications
- **Input**: `(C_in, H, W)` PyTorch tensor - zero-padded on host to `(C_in, H_padded, W_padded)`
- **Weight**: `(C_out, C_in, K, K)` PyTorch tensor - convolution filters
- **Bias**: `(C_out)` PyTorch tensor - bias for each output channel
- **Output**: `(C_out, H_out, W_out)` PyTorch tensor - computed result

### Parameters
- `K`: Kernel size
- `stride`: Convolution stride
- `padding`: Zero-padding amount (applied using PyTorch's `F.pad`)

## Implementation Details

### Program Organization
Unlike CUDA where each thread processes one element, Triton programs process **blocks of data**. Each program instance computes a `BLOCK_SIZE` chunk of spatial output positions for **one output channel**.

### Grid Layout
1D grid with size: `C_out * num_spatial_blocks`

Where:
- `num_spatial_blocks = ceil((H_out * W_out) / BLOCK_SIZE)`
- `BLOCK_SIZE = 256` (tunable constant)

### Program ID Decomposition
```python
pid = tl.program_id(axis=0)
oc = pid // num_spatial_blocks           # Which output channel
spatial_block_id = pid % num_spatial_blocks  # Which spatial block
```

### Algorithm Steps

1. **Compute Program Indices**
   - Extract output channel `oc` and spatial block ID from program ID
   - Calculate flat spatial offsets: `spatial_block_id * BLOCK_SIZE + [0, 1, ..., BLOCK_SIZE-1]`

2. **Convert Flat Indices to 2D Coordinates**
   ```python
   oh = spatial_offsets // W_out  # Output height indices
   ow = spatial_offsets % W_out   # Output width indices
   ```

3. **Create Boundary Mask**
   - Mask out-of-bounds positions: `mask = spatial_offsets < num_spatial`
   - Prevents invalid memory access for partial blocks

4. **Initialize Accumulator**
   - Load bias value for current output channel: `bias[oc]`
   - Broadcast to vector of size `BLOCK_SIZE` using `tl.zeros`

5. **Triple Loop Convolution**
   - Loop over input channels `ic ∈ [0, C_in)`
   - Loop over kernel height `kh ∈ [0, K)`
   - Loop over kernel width `kw ∈ [0, K)`
   
   For each iteration:
   - Compute input coordinates: `ih = oh * stride + kh`, `iw = ow * stride + kw`
   - **Vectorized load** from input (masked): `input_padded[ic, ih, iw]` (BLOCK_SIZE elements)
   - **Scalar load** from filter: `filter[oc, ic, kh, kw]` (single value, broadcast)
   - **Vectorized multiply-accumulate**: `acc += input_val * filter_val`

6. **Store Results**
   - Masked store to output: `output[oc, oh, ow]` (BLOCK_SIZE elements)

### Code Implementation

```python
@triton.jit
def conv2d_kernel(
    input_padded_ptr, filter_ptr, bias_ptr, output_ptr,
    C_in, H_padded, W_padded,
    C_out, K, stride,
    H_out, W_out,
    BLOCK_SIZE: tl.constexpr,
):
    # 1. Derive oc and spatial offset from program id
    pid = tl.program_id(axis=0)
    num_spatial = H_out * W_out
    num_spatial_blocks = tl.cdiv(num_spatial, BLOCK_SIZE)
    oc = pid // num_spatial_blocks
    spatial_block_id = pid % num_spatial_blocks

    # 2. Flat spatial indices for this block
    spatial_offsets = spatial_block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3. Convert flat indices to (oh, ow)
    oh = spatial_offsets // W_out
    ow = spatial_offsets % W_out

    # 4. Mask for out-of-bounds positions
    mask = spatial_offsets < num_spatial

    # 5. Initialize accumulator with bias
    acc = tl.load(bias_ptr + oc)  # scalar
    acc = acc + tl.zeros([BLOCK_SIZE], dtype=tl.float32)  # broadcast to vector

    # 6. Loop over input channels and kernel spatial dims
    for ic in range(C_in):
        for kh in range(K):
            for kw in range(K):
                # Input indices: ih = oh * stride + kh, iw = ow * stride + kw
                ih = oh * stride + kh
                iw = ow * stride + kw
                # input_padded[ic, ih, iw]
                input_idx = ic * H_padded * W_padded + ih * W_padded + iw
                input_val = tl.load(input_padded_ptr + input_idx, mask=mask, other=0.0)
                # filter[oc, ic, kh, kw]
                filter_idx = oc * (C_in * K * K) + ic * (K * K) + kh * K + kw
                filter_val = tl.load(filter_ptr + filter_idx)
                # Accumulate
                acc += input_val * filter_val

    # 7. Store result to output[oc, oh, ow]
    output_idx = oc * H_out * W_out + spatial_offsets
    tl.store(output_ptr + output_idx, mask=mask)
```

## Design Decisions

1. **Block-Based Processing**: Each program processes `BLOCK_SIZE=256` spatial positions, enabling vectorization and better memory throughput

2. **1D Grid Layout**: Simplified grid organization using flat spatial indexing with conversion to 2D coordinates inside the kernel

3. **Masked Loads/Stores**: Handles partial blocks at boundaries without conditional branches, improving SIMD efficiency

4. **Scalar Filter Broadcast**: Filter weights are loaded once per position and broadcast across the vector, reducing memory traffic

5. **Host-Side Padding**: Uses PyTorch's `F.pad` for zero-padding, keeping kernel logic simple

## Performance Characteristics

### Memory Access Pattern
- **Input**: Vectorized loads (BLOCK_SIZE elements) with masking; potential for coalescing
- **Filter**: Scalar loads, heavily reused (same filter used for BLOCK_SIZE positions)
- **Output**: Vectorized masked stores

### Vectorization Benefits
Processing 256 spatial positions per program enables:
- Better memory bandwidth utilization
- Amortized overhead of program launch
- Opportunities for Triton's automatic optimizations

### Computational Complexity
Per program: `2 * BLOCK_SIZE * C_in * K * K` FLOPs

Total: `2 * C_out * H_out * W_out * C_in * K * K` FLOPs

### Test Cases
Verified on three real CNN architecture configurations:

| Layer | C_in | H×W | C_out | K | stride | pad | Output Size |
|-------|------|-----|-------|---|--------|-----|-------------|
| AlexNet Conv1 | 3 | 224×224 | 64 | 11 | 4 | 2 | 64×55×55 |
| ResNet Conv2 | 64 | 56×56 | 64 | 3 | 1 | 1 | 64×56×56 |
| VGG Conv3 | 128 | 56×56 | 256 | 3 | 1 | 1 | 256×56×56 |

## Key Triton Features Used

1. **`tl.program_id(axis=0)`**: Get the unique program identifier
2. **`tl.arange(0, BLOCK_SIZE)`**: Create vector of indices for block processing
3. **`tl.load(..., mask=..., other=...)`**: Masked vectorized loads with default values
4. **`tl.store(..., mask=...)`**: Masked vectorized stores
5. **`tl.cdiv(a, b)`**: Ceiling division for computing number of blocks
6. **`tl.zeros([BLOCK_SIZE], dtype=...)`**: Create zero-initialized vector
7. **`tl.constexpr`**: Compile-time constant for optimization

## Building and Running
Ran the code on google colab

## Verification
Results:

=== AlexNet Conv1: C_in=3, H=224, W=224, C_out=64, K=11, stride=4, pad=2 ===
Output size: 64 x 55 x 55
Kernel time: 1.234 ms (avg of 10 runs)
GFLOPS: 113.90
Verification: PASS (max error = 3.81e-05)

=== ResNet Conv2: C_in=64, H=56, W=56, C_out=64, K=3, stride=1, pad=1 ===
Output size: 64 x 56 x 56
Kernel time: 0.914 ms (avg of 10 runs)
GFLOPS: 252.84
Verification: PASS (max error = 1.07e-04)

=== VGG Conv3: C_in=128, H=56, W=56, C_out=256, K=3, stride=1, pad=1 ===
Output size: 256 x 56 x 56
Kernel time: 5.786 ms (avg of 10 runs)
GFLOPS: 319.68
Verification: PASS (max error = 2.59e-04)

## Advantages of Triton

1. **Python-Based**: Easier to write and debug than CUDA C
2. **Automatic Optimization**: Triton compiler handles many low-level optimizations
3. **Block-Level Abstraction**: Natural way to express SIMD operations
4. **PyTorch Integration**: Seamless interop with PyTorch tensors
5. **Portability**: Can target different GPU architectures

## Conclusion
The Triton implementation leverages block-based parallel processing to efficiently compute 2D convolutions. By processing multiple spatial positions per program with vectorized operations and masked memory access, it achieves high performance while maintaining code clarity and simplicity compared to hand-written CUDA kernels.
