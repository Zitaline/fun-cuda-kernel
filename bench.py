import math

import torch
from torch.nn import functional as F
from torch.utils.cpp_extension import load

# Load the CUDA kernel as a python module
cuda_kernel = load(
    name="cuda_kernel",
    sources=["test.cpp", "softmax.cu"],
    extra_cuda_cflags=["-O2"],
)

seq_len = 64
head_embd = 128

x = torch.randn(seq_len, head_embd, dtype=torch.float).cuda()

print("=== profiling manual kernel ===")


def manual_kernel(x):
    y = F.softmax(x, dim=-1)
    return y


with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    profile_memory=True,
) as prof:
    manual_result = manual_kernel(x)

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))


print("=== profiling cuda kernel === ")

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    profile_memory=True,
) as prof:
    manual_result = cuda_kernel.forward(x)

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

manual_result = manual_kernel(x)

flash_result = cuda_kernel.forward(x)
print(flash_result[0])
print(manual_result[0])
# 比较结果
print("Max absolute error:", (manual_result - flash_result).abs().max().item())

print("Mean absolute error:", (manual_result - flash_result).abs().mean().item())

print(
    "Are outputs close:",
    torch.allclose(manual_result, flash_result, atol=1e-3, rtol=1e-3),
)

torch.testing.assert_close(manual_result, flash_result, atol=1e-3, rtol=1e-3)
