"""Benchmark ApplyLUTFast on a synthetic 4K image."""

import time
import torch
from nodes import ApplyLUTFast

IMG_H, IMG_W = 2160, 3840  # 4K UHD
WARMUP, RUNS = 3, 10

device = torch.device("mps" if torch.backends.mps.is_available()
                       else "cuda" if torch.cuda.is_available()
                       else "cpu")

print(f"Device : {device}")
print(f"Image  : {IMG_W}x{IMG_H} ({IMG_W * IMG_H / 1e6:.1f} MP)")

image = torch.rand(1, IMG_H, IMG_W, 3, device=device)
node = ApplyLUTFast()
kwargs = dict(
    image=image,
    lut_file="Lomography X-Pro Slide 200.cube",
    gamma_correction=True,
    clip_values=True,
    strength=1.0,
)

# warmup (LUT parsing + tensor caching + GPU kernel compilation)
for _ in range(WARMUP):
    node.execute(**kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

# timed runs
times = []
for _ in range(RUNS):
    t0 = time.perf_counter()
    node.execute(**kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    times.append(time.perf_counter() - t0)

avg = sum(times) / len(times)
best = min(times)
worst = max(times)
print(f"\n{RUNS} runs  —  avg {avg*1000:.1f} ms  |  best {best*1000:.1f} ms  |  worst {worst*1000:.1f} ms")
