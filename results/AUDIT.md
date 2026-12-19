# Stage 1 · Regular and depthwise separable convolution

This run used the Core Ultra 9 285K and RTX A6000 in [the hardware snapshot](layers_hardware.txt). Another GPU workload was active at the start, with device utilization already at 97%. These results describe a shared machine. Repeat on an idle GPU before using small latency differences for deployment decisions.

## Layer performance

At batch 16, 64 channels and 56 × 56 spatial resolution, a 3 × 3 regular convolution took **0.158 ms** versus **0.140 ms** for depthwise plus pointwise. The arithmetic reduction was **7.89×** and the measured speedup **1.12×**. Across the 16 controlled configurations the median speedup was **1.66×**, ranging from 1.12× to 4.90×. The largest gain occurred at 256 channels. Increasing width to 512 reduced the gain to 2.88×. The FLOP ratio alone is a poor latency predictor.

![Layer timings and arithmetic reduction](gpu.png)

The estimated ridge point is 50.4 FLOP/byte using the [nominal RTX A6000 specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/productspage/quadro/quadro-desktop/v2/NVIDIA%20Professional%20Graphics%20Line%20Card.pdf). At the baseline, regular convolution achieved 23.46 TFLOP/s at 143.2 FLOP/byte. DWS achieved 3.34 TFLOP/s at 9.12 FLOP/byte. The extra intermediate activation and lower arithmetic work put DWS on the bandwidth side of the nominal roof. This is consistent with memory sensitivity. Estimated bytes cannot distinguish DRAM saturation from cache effects, kernel overhead or GPU contention.

![Estimated roofline](roofline.png)

## CPU scaling

At batch 8, the ascending sweep peaked at 23 threads for both convolutions. Regular achieved 13.01× speedup (56.6% efficiency) and DWS 5.90× (25.6%). Both regressed below single-thread performance at 24 threads.

![CPU scaling](cpu.png)

[Four additional trials](cpu_recheck.csv) reproduced approximately 24 ms for regular and 48 ms for DWS at 24 threads. Testing 23 immediately after 24 preserved most of this slowdown. Order dependence makes the initial 23-thread peak unreliable. Scheduling and thread-pool effects warrant investigation. The sweep measures convolution threads, so it cannot select an augmentation worker count.

## CIFAR-10 comparison

Both models completed ten epochs on all 50,000 training images. [Independent verification](verification.txt) reloaded the checkpoints, reproduced both accuracies on 10,000 test images, checked model operation counts and confirmed CUDA events in both traces. The earlier interrupted run is excluded.

| Metric | Regular | DWS |
|---|---:|---:|
| Final test accuracy | 86.41% | 86.05% |
| Parameters | 4,673,066 | 540,298 |
| MFLOP per image | 379.27 | 45.86 |
| Training seconds | 90.33 | 49.50 |
| Batch 1 latency in ms | 0.572 | 0.177 |
| Batch 128 images/s | 20,482 | 73,311 |

DWS used 8.27× fewer FLOPs per image, trained 1.82× faster and delivered 3.58× the batch throughput. The 0.36 percentage point accuracy difference comes from one seed. Replicate training before concluding that either model has a consistent accuracy advantage. GPU activity was near 100% for both runs and includes other workloads. Regular batch 128 latency had a wide interquartile range of 4.26–6.30 ms.

![Training curves](training.png)

![Model comparison](models.png)

## Stage 2 candidate

![Training step breakdown](pipeline.png)

**Test parallel per-image crop and flip on DWS first.** The main Python thread processes 128 independent samples sequentially before stacking. This took 2.21 ms per batch for DWS (10.64%) and 2.20 ms for regular (7.32%). Single-process fetching and collation took another 4.61% and 3.74%, respectively. Backpropagation had the largest share, but its GPU kernels already execute in parallel. Postprocessing uses a batched GPU reduction.

The synchronized stage totals are about 20.8 ms for DWS and 30.1 ms for regular. Normal training averages about 12.7 and 23.1 ms per step respectively. Synchronizing each stage changes overlap and adds overhead. Under the synchronized measurement alone, eliminating augmentation entirely would cap speedup at roughly 1.12× for DWS and 1.08× for regular. These bounds do not predict the actual unsynchronized gain.

For Stage 2, compare the serial loop against persistent workers on identical images with identical crop and flip choices. Preserve image order and labels. Include dispatch and gathering costs, verify pixel equality, and repeat the end-to-end comparison without per-stage barriers. An overhead above roughly 2.2 ms per batch could consume all local savings.
