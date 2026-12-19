import time
from copy import deepcopy
from functools import partial

import torch
from thop import profile

from .common import OUT, measure, write
from .layers import KINDS
from .models import network
from .pipeline import BATCH, audit, loaders, step


@torch.no_grad()
def evaluate(model, test, preprocess):
    model.eval()
    correct = torch.zeros((), device="cuda")
    for x, y in test:
        pred = model(preprocess(x).cuda()).argmax(1)
        correct += (pred == y.cuda()).sum()
    return 100 * correct.item() / len(test.dataset)


def train(epochs):
    history, models, stages = [], [], []
    for kind in KINDS:
        train_set, test, preprocess = loaders()
        torch.manual_seed(706)
        model = network(kind)

        # Count conv and linear MACs alone, consistent with layer benchmarks.
        def ignore(module, inputs, output):
            pass

        macs, _ = profile(
            deepcopy(model),
            inputs=(torch.zeros(1, 3, 32, 32),),
            custom_ops={
                torch.nn.BatchNorm2d: ignore,
                torch.nn.AdaptiveAvgPool2d: ignore,
            },
            verbose=False,
        )
        model.cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        # Warm up CUDA forward and backward without changing training state.
        warm = deepcopy(model)
        dummy = torch.zeros(BATCH, 3, 32, 32, device="cuda")
        for _ in range(5):
            warm(dummy).sum().backward()
            warm.zero_grad(set_to_none=True)
        del warm, dummy
        torch.manual_seed(706)
        for epoch in range(1, epochs + 1):
            model.train()
            loss = correct = 0
            torch.cuda.synchronize()
            start = time.perf_counter()
            iterator = iter(train_set)
            activity = []
            for i in range(len(train_set)):
                value, hits = step(iterator, model, optimizer, preprocess)
                loss += value
                correct += hits
                if i % 25 == 0:
                    activity.append(torch.cuda.utilization())
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            schedule.step()
            n = len(train_set.dataset)
            history.append(
                {
                    "kind": kind,
                    "epoch": epoch,
                    "loss": loss.item() / n,
                    "train_pct": 100 * correct.item() / n,
                    "test_pct": evaluate(model, test, preprocess),
                    "seconds": seconds,
                    "images_s": n / seconds,
                    "device_pct": sum(activity) / len(activity),
                }
            )
            print(history[-1], flush=True)
            write("epochs", history)
        torch.save(model.state_dict(), OUT / f"{kind}.pt")
        for batch in (1, BATCH):
            x = preprocess(next(iter(test))[0][:batch]).cuda()
            timing = measure(partial(model, x), repeats=50)
            models.append(
                dict(
                    kind=kind,
                    batch=batch,
                    **timing,
                    images_s=1000 * batch / timing["ms"],
                    parameters=sum(p.numel() for p in model.parameters()),
                    flops_image=int(2 * macs),
                    test_pct=history[-1]["test_pct"],
                    train_s=sum(r["seconds"] for r in history if r["kind"] == kind),
                )
            )
        write("models", models)
        stages.extend(audit(kind, model, optimizer, train_set, preprocess))
        write("pipeline", stages)
