"""Cross-check the completed audit against saved weights and the test split."""

import gzip
import json
import math

import torch
from torch import nn

from stage1.common import OUT
from stage1.layers import KINDS, cases
from stage1.models import network
from stage1.pipeline import loaders
from stage1.plots import read
from stage1.train import evaluate


def validate(kind, test, preprocess):
    model = network(kind)
    model.load_state_dict(
        torch.load(OUT / f"{kind}.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    # Independently count products from actual spatial output dimensions.
    counts = []

    def count(layer, inputs, output):
        counts.append(layer.weight.numel() * math.prod(output.shape[2:]))

    handles = [
        layer.register_forward_hook(count)
        for layer in model.modules()
        if isinstance(layer, (nn.Linear, nn.Conv2d))
    ]
    model(torch.zeros(1, 3, 32, 32))
    for handle in handles:
        handle.remove()
    rows = [r for r in read("models") if r["kind"] == kind]
    assert len(rows) == 2
    accuracy = evaluate(model.cuda(), test, preprocess)
    for row in rows:
        assert int(row["flops_image"]) == 2 * sum(counts)
        assert int(row["parameters"]) == sum(p.numel() for p in model.parameters())
        assert abs(accuracy - float(row["test_pct"])) < 0.02
    stages = [r for r in read("pipeline") if r["kind"] == kind]
    assert math.isclose(sum(float(r["percent"]) for r in stages), 100)
    with gzip.open(OUT / f"{kind}.json.gz") as f:
        events = json.load(f)["traceEvents"]
    kernels = sum(e.get("cat") == "kernel" for e in events)
    assert kernels
    names = {e.get("name") for e in events}
    assert all("pipeline/" + r["stage"] in names for r in stages)
    print(
        kind,
        accuracy,
        "test accuracy (%),",
        kernels,
        "kernel events,",
        2 * sum(counts),
        "FLOPs/image",
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    assert len(read("gpu")) == 2 * len(list(cases()))
    train, test, preprocess = loaders()
    assert (len(train.dataset), len(test.dataset)) == (50000, 10000)
    for kind in KINDS:
        validate(kind, test, preprocess)
