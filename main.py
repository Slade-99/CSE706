"""Run the CSE706 performance audit from the project root."""

import argparse

from stage1.common import setup
from stage1.layers import cpu, gpu, recheck
from stage1.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", nargs="?", choices=["all", "layers", "train", "plots"], default="all"
    )
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.task != "plots":
        setup()
    if args.task in ("layers", "all"):
        gpu()
        cpu()
        recheck()
    if args.task in ("train", "all"):
        train(args.epochs)
    from stage1.plots import render

    render()


if __name__ == "__main__":
    main()
