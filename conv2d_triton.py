import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import time

# ===========================================================================
# TODO: Implement the Triton convolution kernel
#
# Each program instance computes a BLOCK_SIZE chunk of output pixels for one
# output channel. The 1D program grid is organized as:
#   program_id = oc * num_spatial_blocks + spatial_block_id
#
# where spatial_block_id indexes a BLOCK_SIZE chunk of the flattened
# (H_out * W_out) output spatial positions.
#
# Steps:
#   1. Derive oc and the spatial offset from tl.program_id(axis=0)
#   2. Convert flat spatial indices to (oh, ow) coordinates
#   3. Create a mask for out-of-bounds spatial positions
#   4. Initialize an accumulator to bias[oc]
#   5. Loop over ic in [0, C_in), kh in [0, K), kw in [0, K):
#        - Compute input indices: ih = oh * stride + kh, iw = ow * stride + kw
#        - Load input_padded[ic, ih, iw] and filter[oc, ic, kh, kw]
#        - Accumulate: acc += input_val * filter_val
#   6. Store the result to output[oc, oh, ow]
# ===========================================================================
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
    tl.store(output_ptr + output_idx, acc, mask=mask)


def conv2d_triton(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor, stride: int, padding: int):
    """
    Launch the Triton conv2d kernel.

    Args:
        input:   (C_in, H, W) float32 tensor
        weight:  (C_out, C_in, K, K) float32 tensor
        bias:    (C_out,) float32 tensor
        stride:  convolution stride
        padding: zero-padding amount

    Returns:
        output:  (C_out, H_out, W_out) float32 tensor
    """
    C_in, H, W = input.shape
    C_out, _, K, _ = weight.shape
    H_padded = H + 2 * padding
    W_padded = W + 2 * padding
    H_out = (H + 2 * padding - K) // stride + 1
    W_out = (W + 2 * padding - K) // stride + 1

    # Pre-pad on host side using PyTorch
    input_padded = F.pad(input, [padding, padding, padding, padding])
    # Ensure contiguous layout
    input_padded = input_padded.contiguous()
    weight = weight.contiguous()
    bias = bias.contiguous()

    output = torch.empty((C_out, H_out, W_out), device=input.device,
                         dtype=torch.float32)

    # Grid: one program per (output_channel, spatial_block)
    BLOCK_SIZE = 256
    num_spatial = H_out * W_out
    num_spatial_blocks = triton.cdiv(num_spatial, BLOCK_SIZE)
    grid = (C_out * num_spatial_blocks,)

    conv2d_kernel[grid](
        input_padded, weight, bias, output,
        C_in, H_padded, W_padded,
        C_out, K, stride,
        H_out, W_out,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return output


def run_test(name, C_in, H, W, C_out, K, stride, pad):
    """Run one convolution test case with timing and verification."""
    print(f"\n=== {name}: C_in={C_in}, H={H}, W={W}, "
          f"C_out={C_out}, K={K}, stride={stride}, pad={pad} ===")

    device = "cuda"
    H_out = (H + 2 * pad - K) // stride + 1
    W_out = (W + 2 * pad - K) // stride + 1
    print(f"Output size: {C_out} x {H_out} x {W_out}")

    torch.manual_seed(42)
    input  = torch.randn(C_in, H, W, device=device)
    weight = torch.randn(C_out, C_in, K, K, device=device)
    bias   = torch.randn(C_out, device=device)

    # Reference: PyTorch's built-in conv2d
    input_4d = input.unsqueeze(0)  # (1, C_in, H, W) for F.conv2d
    ref = F.conv2d(input_4d, weight, bias, stride=stride, padding=pad)
    ref = ref.squeeze(0)  # back to (C_out, H_out, W_out)

    # Warmup
    _ = conv2d_triton(input, weight, bias, stride, pad)
    torch.cuda.synchronize()

    # Timed runs
    num_runs = 10
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_runs):
        out = conv2d_triton(input, weight, bias, stride, pad)
        torch.cuda.synchronize()
    end = time.perf_counter()

    avg_ms = (end - start) / num_runs * 1000
    flops = 2.0 * C_out * H_out * W_out * C_in * K * K
    gflops = flops / (avg_ms * 1e6)

    print(f"Kernel time: {avg_ms:.3f} ms (avg of {num_runs} runs)")
    print(f"GFLOPS: {gflops:.2f}")

    # Verification
    max_err = (out - ref).abs().max().item()
    passed = torch.allclose(out, ref, atol=1e-2)
    print(f"Verification: {'PASS' if passed else 'FAIL'} (max error = {max_err:.2e})")


if __name__ == "__main__":
    test_cases = [
        ("AlexNet Conv1",  3,   224, 224, 64,  11, 4, 2),
        ("ResNet Conv2",   64,  56,  56,  64,  3,  1, 1),
        ("VGG Conv3",      128, 56,  56,  256, 3,  1, 1),
    ]

    for args in test_cases:
        run_test(*args)
