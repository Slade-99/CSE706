import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT
from .layers import KINDS

COLORS = ["#28528e", "#cd572e"]


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def synthetic():
    data = read("gpu")
    reg, dws = data[::2], data[1::2]
    labels = [
        "/".join(r[k] for k in ("batch", "channels", "size", "kernel")) for r in reg
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    y = np.arange(len(labels))
    for ax, series, names, title in [
        (
            axes[0],
            [values(reg, "ms"), values(dws, "ms")],
            KINDS,
            "Median latency (ms, log scale)",
        ),
        (
            axes[1],
            [values(reg, "flops") / values(dws, "flops"), values(dws, "speedup")],
            ["FLOP ratio", "Measured speedup"],
            "Regular / DWS (×)",
        ),
    ]:
        for i, (v, name) in enumerate(zip(series, names)):
            ax.barh(y + (i - 0.5) * 0.38, v, 0.38, color=COLORS[i], label=name)
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    axes[0].set_xscale("log")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Batch / channels / side / kernel")
    save(fig, "gpu")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.geomspace(2, 1500)
    ax.loglog(
        x,
        np.minimum(768 * x, 38700),
        color="#424957",
        label="RTX A6000 nominal FP32 roof",
    )
    for rows, name, color in zip([reg, dws], KINDS, COLORS):
        ax.scatter(
            values(rows, "intensity"), values(rows, "gflops"), label=name, color=color
        )
    ax.set(
        xlabel="Estimated arithmetic intensity (FLOP/byte)",
        ylabel="Achieved GFLOP/s",
        title="FP32 convolution on a shared GPU",
    )
    ax.legend()
    save(fig, "roofline")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    data = read("cpu")
    for kind, color in zip(KINDS, COLORS):
        rows = [r for r in data if r["kind"] == kind]
        for ax, key, label in zip(
            axes, ["speedup", "efficiency"], ["Speedup (×)", "Parallel efficiency"]
        ):
            ax.plot(
                values(rows, "threads"),
                values(rows, key),
                "o-",
                ms=4,
                color=color,
                label=kind,
            )
            ax.set(xlabel="CPU threads", ylabel=label)
    axes[0].legend()
    axes[1].axhline(1, ls=":", color="gray")
    save(fig, "cpu")


def training():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    history = read("epochs")
    for kind, color in zip(KINDS, COLORS):
        rows = [r for r in history if r["kind"] == kind]
        for ax, key, label in zip(
            axes.flat,
            ["test_pct", "loss", "images_s", "device_pct"],
            [
                "Test accuracy (%)",
                "Training loss",
                "Training images/s",
                "Whole GPU utilization (%)",
            ],
        ):
            ax.plot(
                values(rows, "epoch"), values(rows, key), "o-", color=color, label=kind
            )
            ax.set(xlabel="Epoch", ylabel=label)
    axes[0, 0].legend()
    save(fig, "training")
    models = read("models")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (key, label, scale) in zip(
        axes.flat,
        [
            ("parameters", "Parameters (M)", 1e6),
            ("flops_image", "MFLOP / image", 1e6),
            ("test_pct", "Final test accuracy (%)", 1),
            ("train_s", "Training time (s)", 1),
            ("ms", "Batch 1 latency (ms)", 1),
            ("images_s", "Batch 128 images/s", 1),
        ],
    ):
        rows = models[1::2] if key == "images_s" else models[::2]
        bars = ax.bar(
            [r["kind"] for r in rows], values(rows, key) / scale, color=COLORS
        )
        ax.bar_label(bars, fmt="%.2f" if key == "test_pct" else "%.3g")
        ax.margins(y=0.22)
        ax.set_title(label)
    save(fig, "models")
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, kind in enumerate(KINDS):
        rows = [r for r in read("pipeline") if r["kind"] == kind]
        y = np.arange(len(rows))
        bars = ax.barh(
            y + (i - 0.5) * 0.4,
            values(rows, "percent"),
            0.4,
            color=COLORS[i],
            label=kind,
        )
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_yticks(y, [r["stage"] for r in rows])
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.legend()
    ax.set_xlabel("Share of synchronized training step (%)")
    save(fig, "pipeline")


def render():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    for file, plot in [("gpu", synthetic), ("cpu", scaling), ("pipeline", training)]:
        if (OUT / (file + ".csv")).exists():
            plot()
