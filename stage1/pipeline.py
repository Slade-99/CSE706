import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from .common import OUT

BATCH = 128


def loaders():
    # Keep augmentation separate so it can be timed independently.
    train = CIFAR10("data", train=True)
    test = CIFAR10("data", train=False)
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    augment = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    )

    def loader(ds, shuffle):
        images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        return DataLoader(
            torch.utils.data.TensorDataset(images, torch.tensor(ds.targets)),
            batch_size=BATCH,
            shuffle=shuffle,
            num_workers=0,
            generator=torch.Generator().manual_seed(706),
        )

    def preprocess(images, run=None):
        if run is not None:
            samples = run(
                "per_image_augmentation", lambda: [augment(image) for image in images]
            )
            return run(
                "stack_normalize",
                lambda: normalize(torch.stack(samples).float().div_(255)),
            )
        return normalize(images.float().div_(255))

    return loader(train, True), loader(test, False), preprocess


def step(iterator, model, optimizer, preprocess, timings=None, trace=False):
    def run(name, fn):
        if trace:
            with record_function("pipeline/" + name):
                return fn()
        if timings is None:
            return fn()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        timings[name].append(1000 * (time.perf_counter() - start))
        return result

    x, y = run("load_collate", lambda: next(iterator))
    x = preprocess(x, run)
    x, y = run("transfer", lambda: (x.cuda(), y.cuda()))
    run("zero_grad", lambda: optimizer.zero_grad(set_to_none=True))
    logits = run("forward", lambda: model(x))
    loss = run("loss", lambda: torch.nn.functional.cross_entropy(logits, y))
    run("backward", loss.backward)
    run("optimizer", optimizer.step)
    correct = run("postprocess", lambda: (logits.detach().argmax(1) == y).sum())
    return loss.detach() * len(y), correct


def audit(kind, model, optimizer, loader, preprocess):
    # Extra updates happen only after final evaluation and checkpointing.
    args = (iter(loader), model.train(), optimizer, preprocess)
    for _ in range(5):
        step(*args)
    torch.cuda.synchronize()
    timings = defaultdict(list)
    for _ in range(30):
        step(*args, timings=timings)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as prof:
        for _ in range(3):
            step(*args, trace=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(OUT / f"{kind}.json.gz"))
    (OUT / f"{kind}.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    )
    total = sum(map(sum, timings.values()))
    return [
        {
            "kind": kind,
            "stage": name,
            "ms": sum(values) / len(values),
            "percent": 100 * sum(values) / total,
        }
        for name, values in timings.items()
    ]
