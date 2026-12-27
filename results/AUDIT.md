# Stage 1 · Regular and depthwise separable convolution

The December 27, 2026 run used a Core Ultra 9 285K and GeForce RTX 5080. The [startup snapshot](hardware.txt) shows 0% GPU utilization and only desktop graphics processes. We sampled compute processes about once per second during the run. No sample showed concurrent compute processes. Short bursts between samples could go undetected. The earlier A6000 run had a competing workload, so differences between runs cannot isolate the effect of changing GPUs.

## Layer performance

At batch 16, 64 channels, 56 × 56 pixels and a 3 × 3 kernel, DWS reduced the operation count by a factor of 7.89. Median latency fell from **0.1222 ms to 0.0828 ms**, a **1.47× speedup**. Across [16 configurations](gpu.csv), the median speedup was 1.96×. The smallest gain was 1.15× at 14 × 14 pixels and the largest was 5.48× with a 7 × 7 kernel. Changing only batch size from 16 to 1 raised speedup to 5.04× despite an unchanged FLOP ratio.

![Layer timings and arithmetic reduction](gpu.png)

The [RTX 5080 nominal peaks](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5080-review) of 56.3 TFLOP/s FP32 and 960 GB/s imply a ridge point of 58.6 FLOP/byte. The baseline regular layer achieved 30.28 TFLOP/s at an estimated 143.2 FLOP/byte. DWS achieved 5.66 TFLOP/s at 9.12 FLOP/byte. Writing and reading the intermediate activation nearly doubles estimated traffic while arithmetic falls. That puts DWS on the bandwidth side of the model. Actual DRAM traffic, cache effects and kernel launch costs were not measured separately.

![Estimated roofline](roofline.png)

## CPU scaling

Both layers peaked at 24 threads in the [batch 8 sweep](cpu.csv). Regular reached 0.852 ms (13.24× speedup, 55.2% efficiency) and DWS reached 0.312 ms (6.25×, 26.0%). DWS remained faster in absolute time despite scaling less efficiently.

![CPU scaling](cpu.png)

[Four alternating-order trials](cpu_recheck.csv) gave 24-thread medians ranging from 0.820 to 0.863 ms for regular and 0.295 to 0.319 ms for DWS. The earlier full-core slowdown did not recur. The DWS range overlaps the 23-thread range of 0.312–0.327 ms. These convolution timings cannot determine the best worker count for image augmentation.

## CIFAR-10 comparison

Both models trained for ten epochs on 50,000 images with seed 706. [Verification](verification.txt) reloaded both checkpoints, reproduced the final accuracies on all 10,000 test images, checked parameter and FLOP counts and confirmed stage markers and CUDA kernels in both traces.

| Metric | Regular CNN | DWS CNN |
|---|---:|---:|
| Test accuracy | 86.71% | 86.38% |
| Parameters | 4,673,066 | 540,298 |
| MFLOP per image | 379.27 | 45.86 |
| Training time excluding evaluation | 27.16 s | 19.40 s |
| Median inference latency, batch 1 | 0.473 ms | 0.279 ms |
| GPU inference throughput, batch 128 | 63,773 images/s | 158,680 images/s |

DWS trained **1.40× faster** and delivered **2.49× the batch-128 throughput** with an 8.27× reduction in FLOPs per image. The regular model scored 33 more correct predictions. A single seed cannot establish a consistent accuracy advantage. For throughput-sensitive inference, DWS was the stronger choice in this run.

[Inference timings](models.csv) cover forward passes with inputs already on the GPU. Batch-128 latency had an interquartile range of 2.002–2.013 ms for regular and 0.805–0.808 ms for DWS. Training includes loading, augmentation, transfer and optimization. [Mean device utilization across epochs](epochs.csv) fell from 96.6% for regular to 71.3% for DWS. These samples include desktop activity.

![Training curves](training.png)

![Model comparison](models.png)

## Stage 2 candidate

![Training step breakdown](pipeline.png)

**Test parallel crop and flip on DWS first.** The serial loop over 128 images took 2.17 ms for each model. Its share of the [synchronized step](pipeline.csv) grew from 21.12% for regular to 30.11% for DWS as GPU work shrank. Backpropagation remained the largest stage at 46.11% and 41.10%, respectively, and already uses parallel GPU kernels.

With synchronization after each stage, a step averaged 10.27 ms for regular and 7.21 ms for DWS. Ordinary training averaged 6.95 and 4.96 ms per step over 3,910 steps each. Eliminating augmentation entirely would yield at most 1.27× and 1.43× speedup under the synchronized measurement. Barriers change overlap, so those bounds cannot predict ordinary training gains.

Compare the serial loop with persistent CPU workers using identical crops, flips, labels and image order. Check pixel equality and include dispatch and collection costs. Measure repeated end-to-end training throughput without per-stage barriers to see whether the change pays off.
