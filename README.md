# Regular vs. depthwise separable convolution

**CSE706 · Parallel Algorithms** | [Stage 1 performance audit](results/AUDIT.md) · [Reproduce the experiments](#reproduce-the-experiments) · [Stage 2 candidate](#stage-2-candidate)

How much faster does a CNN run when it needs fewer floating-point operations? This project compares regular convolution with depthwise separable convolution (DWS) on synthetic tensors and CIFAR-10. DWS filters each channel independently, then mixes channels with a 1 × 1 convolution.

**The DWS model needed 8.27× fewer FLOPs per image.** It trained 1.40× faster and processed 2.49× as many images per second at batch size 128. The gap between arithmetic savings and measured speedup motivates the pipeline analysis.

## Stage 1 results

Both models trained for 10 epochs on 50,000 images. Reloading the saved checkpoints reproduced the [test accuracies](results/verification.txt) on all 10,000 test images.

| Metric | Regular CNN | DWS CNN |
|---|---:|---:|
| Test accuracy | 86.71% | 86.38% |
| Parameters | 4,673,066 | 540,298 |
| MFLOP per image | 379.27 | 45.86 |
| Training time excluding evaluation | 27.16 s | 19.40 s |
| Median inference latency, batch 1 | 0.473 ms | 0.279 ms |
| GPU inference throughput, batch 128 | 63,773 images/s | 158,680 images/s |

> **Measurement context** — The RTX 5080 started at 0% utilization. Roughly one-second samples showed no concurrent compute workload. Desktop graphics remained active. Both hardware and load changed since the A6000 run, so the two runs cannot isolate the effect of GPU contention. The regular model led by 0.33 percentage points on one seed. More seeds are needed to establish an accuracy advantage.

![Test accuracy, loss, training throughput and device utilization over ten epochs](results/training.png)

## Explore the experiments

| Experiment | What the measurements show | Evidence |
|---|---|---|
| GPU layers | DWS speedup ranged from 1.15× to 5.48× across 16 configurations. | [Chart](results/gpu.png) · [CSV](results/gpu.csv) |
| Roofline | The baseline DWS layer had substantially lower estimated arithmetic intensity. | [Chart](results/roofline.png) · [Analysis](results/AUDIT.md#layer-performance) |
| CPU scaling | Both layers peaked at 24 threads. Repeat trials confirmed that the earlier slowdown did not recur. | [Chart](results/cpu.png) · [CSV](results/cpu.csv) · [Repeat trials](results/cpu_recheck.csv) |
| CIFAR-10 models | The smaller DWS model achieved higher inference throughput. | [Chart](results/models.png) · [Models](results/models.csv) · [Epochs](results/epochs.csv) |
| Pipeline profiling | Per-image augmentation accounted for 30.11% of the synchronized DWS step. | [CSV](results/pipeline.csv) · [Regular profile](results/regular.txt) · [DWS profile](results/dws.txt) |

## Stage 2 candidate

The first candidate for parallelization is the **per-image crop and flip loop** in [the training pipeline](stage1/pipeline.py). It processes 128 independent images sequentially and takes about 2.17 ms per batch for either model. Backpropagation takes longer, but its GPU kernels already run in parallel.

![Time spent in each stage of a synchronized training step](results/pipeline.png)

Augmentation took 30.11% of the synchronized DWS step and 21.12% of the regular step. Start with DWS and compare serial augmentation with persistent CPU workers while preserving image order, labels and random crop and flip choices. Include worker overhead and measure ordinary training throughput because synchronizing every stage changes how much work can overlap.

## Reproduce the experiments

The recorded run used Linux, an Intel Core Ultra 9 285K, an NVIDIA GeForce RTX 5080, Python 3.12.16 and PyTorch 2.16.0 with CUDA 13.2. See the [hardware and software snapshot](results/hardware.txt). Run commands from the repository root.

### 1. Prepare the environment

Skip the first command if the Conda environment already exists.

```bash
conda create -n paralgo python=3.12 -y
conda activate paralgo
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 2. Download CIFAR-10 and run the audit

Skip the download if the extracted dataset is already in `data/cifar-10-batches-py/`.

```bash
python download_cifar10.py
python main.py all --epochs 10
python -m tests.verify | tee results/verification.txt
```

Verification reloads both checkpoints, checks test accuracy and FLOP counts, and confirms CUDA events in each profiler trace. A fresh clone needs a full run to generate these local files.

### 3. Run individual tasks

| Command | Purpose |
|---|---|
| `python -m tests.smoke` | Exercise training and profiling with temporary synthetic data on CUDA |
| `python main.py layers` | Run GPU benchmarks, roofline analysis and CPU scaling |
| `python main.py train --epochs 10` | Train, evaluate and profile both CNNs |
| `python main.py plots` | Regenerate charts from the available CSV files |

**Reruns replace corresponding files in `results/`.** Copy any results you want to preserve before rerunning. Git includes the report, charts, completed measurements and text summaries. Datasets, checkpoints, raw profiler traces, logs and interrupted runs stay local. New report files need an entry in [the results allowlist](.gitignore).

## Methods and code

- [Layer benchmarks](stage1/layers.py) vary one dimension at a time around batch 16, 64 channels, 56 × 56 pixels and a 3 × 3 kernel. CPU tests use batch 8 and sweep one through 24 threads.
- [Timing utilities](stage1/common.py) use CUDA events on GPU and wall time on CPU. Eight warm-ups precede 15 layer or 50 inference measurements. CSVs report medians and quartiles. FP32 is used with TF32 disabled.
- [Roofline plots](stage1/plots.py) use [RTX 5080 specifications](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5080-review) of 56.3 TFLOP/s and 960 GB/s. Adjust these constants for another GPU. Traffic estimates include the DWS intermediate write and read. No DRAM counters were collected.
- [Model definitions](stage1/models.py) share a stem and seven matched blocks. [Training](stage1/train.py) uses seed 706, batch size 128, AdamW with initial learning rate 0.003, cosine decay and four CPU threads. THOP counts convolution and linear operations with two FLOPs per multiply-accumulate.
- [Profiling](stage1/pipeline.py) measures 30 synchronized training steps after five warm-ups. Three additional steps produce local Chrome traces. Decompress the `.json.gz` files and search for `pipeline/` ranges in a trace viewer.
