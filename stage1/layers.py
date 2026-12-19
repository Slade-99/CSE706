from functools import partial

import torch
from torch import nn

from .common import CORES, measure, write

KINDS = ("regular", "dws")


def conv(kind, cin, cout, k=3, stride=1):
    spatial = nn.Conv2d(
        cin,
        cout if kind == "regular" else cin,
        k,
        stride,
        k // 2,
        groups=1 if kind == "regular" else cin,
        bias=False,
    )
    if kind == "regular":
        return spatial
    return nn.Sequential(spatial, nn.Conv2d(cin, cout, 1, bias=False))


def costs(kind, b, c, h, k):
    weights = c * c * k * k if kind == "regular" else c * (k * k + c)
    flops = 2 * b * h * h * weights
    # One read/write per activation per kernel, weights read once.
    traffic = 4 * (weights + b * c * h * h * (2 if kind == "regular" else 4))
    return flops, traffic


def cases():
    base = (16, 64, 56, 3)
    yield base
    for i, values in enumerate(
        ((1, 4, 64, 128, 256), (32, 128, 256, 512), (14, 28, 112, 224), (5, 7))
    ):
        for v in values:
            yield base[:i] + (v,) + base[i + 1 :]


def gpu():
    rows = []
    for b, c, h, k in cases():
        x = torch.randn(b, c, h, h, device="cuda")
        for kind in KINDS:
            op = conv(kind, c, c, k).cuda()
            timing = measure(partial(op, x))
            flops, traffic = costs(kind, b, c, h, k)
            if kind == "regular":
                baseline = timing["ms"]
            rows.append(
                dict(
                    batch=b,
                    channels=c,
                    size=h,
                    kernel=k,
                    kind=kind,
                    **timing,
                    flops=flops,
                    estimated_bytes=traffic,
                    intensity=flops / traffic,
                    gflops=flops / timing["ms"] / 1e6,
                    speedup=baseline / timing["ms"],
                    gpu_pct=torch.cuda.utilization(),
                )
            )
        write("gpu", rows)


def cpu():
    rows = []
    previous = torch.get_num_threads()
    x = torch.randn(8, 64, 56, 56)
    for kind in KINDS:
        op = conv(kind, 64, 64)
        for threads in range(1, CORES + 1):
            torch.set_num_threads(threads)
            timing = measure(partial(op, x), gpu=False)
            if threads == 1:
                baseline = timing["ms"]
            speed = baseline / timing["ms"]
            rows.append(
                dict(
                    kind=kind,
                    threads=threads,
                    **timing,
                    speedup=speed,
                    efficiency=speed / threads,
                )
            )
    torch.set_num_threads(previous)
    write("cpu", rows)


def recheck():
    """Retest the observed full-core slowdown in alternating order."""
    previous = torch.get_num_threads()
    x = torch.randn(8, 64, 56, 56)
    rows = []
    for kind in KINDS:
        op = conv(kind, 64, 64)
        for trial in range(4):
            counts = sorted({1, max(1, CORES - 1), CORES}, reverse=bool(trial % 2))
            for threads in counts:
                torch.set_num_threads(threads)
                rows.append(
                    dict(
                        kind=kind,
                        trial=trial + 1,
                        threads=threads,
                        **measure(partial(op, x), gpu=False),
                    )
                )
    write("cpu_recheck", rows)
    torch.set_num_threads(previous)
