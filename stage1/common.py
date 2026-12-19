import csv
import platform
import statistics
import subprocess
import time
from pathlib import Path

import psutil
import torch
import torchvision

OUT = Path("results")
OUT.mkdir(exist_ok=True)
CORES = min(psutil.cpu_count(logical=False), len(psutil.Process().cpu_affinity()))


def setup():
    torch.manual_seed(706)
    torch.set_num_threads(min(4, CORES))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with (OUT / "hardware.txt").open("w") as f:
        print(
            platform.platform(),
            platform.python_version(),
            torch.__version__,
            torchvision.__version__,
            torch.version.cuda,
            torch.backends.cudnn.version(),
            "FP32, TF32 disabled",
            file=f,
            flush=True,
        )
        for cmd in (["lscpu"], ["nvidia-smi"]):
            subprocess.run(cmd, stdout=f, check=True)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def measure(fn, gpu=True, repeats=15):
    for _ in range(8):
        fn()
    if gpu:
        torch.cuda.synchronize()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for _ in range(repeats):
        if gpu:
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            t = time.perf_counter()
            fn()
            samples.append(1000 * (time.perf_counter() - t))
    q = statistics.quantiles(samples, n=4)
    return {"ms": statistics.median(samples), "q1_ms": q[0], "q3_ms": q[2]}
