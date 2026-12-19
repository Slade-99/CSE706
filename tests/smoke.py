"""Exercise both full training and profiling paths without touching real results."""

import os
import tempfile
from contextlib import chdir
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from stage1.common import setup
from stage1.layers import conv, costs
from stage1.train import train


def fake(*args, **kwargs):
    n = 128 * 39 if kwargs["train"] else 128
    return SimpleNamespace(
        data=np.zeros((n, 32, 32, 3), dtype=np.uint8),
        targets=[i % 10 for i in range(n)],
    )


for kind in ("regular", "dws"):
    layer = conv(kind, 32, 32, 5)
    assert layer(torch.zeros(2, 32, 14, 14)).shape == (2, 32, 14, 14)
    assert costs(kind, 2, 32, 14, 5)[0] == 4 * 14 * 14 * sum(
        p.numel() for p in layer.parameters()
    )

with (
    tempfile.TemporaryDirectory(dir=".") as folder,
    patch("stage1.pipeline.CIFAR10", fake),
    chdir(folder),
):
    os.mkdir("results")
    setup()
    train(1)
    from stage1.plots import render

    render()
    for kind in ("regular", "dws"):
        assert os.path.getsize(f"results/{kind}.json.gz") > 1000
