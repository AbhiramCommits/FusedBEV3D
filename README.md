# FusedBEV3D

A small PyTorch model that finds and tracks cars, people and other road users in 3D from cameras, lidar or both. It maps
both sensors onto one grid seen from above (bird's-eye view, BEV). I trained it on real nuScenes-mini drives and on
synthetic scenes, and measured what happens when a sensor is missing.

**Measured on:** nuScenes-mini on one NVIDIA A40; synthetic scenes on a laptop CPU.

## Results

### Real data: nuScenes-mini

Trained from scratch on the 323 `mini_train` frames and scored on the 81 `mini_val` frames with the official nuScenes
code. Mean ± standard deviation over 3 seeds; higher is better.

| Trained on | Tested with | mAP | NDS | AMOTA |
| --- | --- | ---: | ---: | ---: |
| Lidar | Lidar | 0.101 ± 0.004 | 0.145 ± 0.004 | 0.134 ± 0.009 |
| Cameras | Cameras | 0.016 ± 0.007 | 0.053 ± 0.017 | 0.000 ± 0.000 |
| Both | Both | 0.095 ± 0.006 | 0.148 ± 0.006 | 0.112 ± 0.007 |
| Both | Lidar only | 0.070 ± 0.020 | 0.129 ± 0.012 | 0.122 ± 0.028 |
| Both | Cameras only | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

- **Fusion did not beat lidar alone.** With 323 training frames the cameras add nothing measurable.
- **The fused model depends on lidar.** Without lidar it finds nothing. Without the cameras it loses 26% of its mAP on
  average, but this differs a lot between seeds: from nothing to half.
- Only cars and pedestrians work well. The other classes are rare in nuScenes-mini, which is the likely reason they score near 0:

| Class | Boxes in `mini_val` | Lidar AP | Camera AP | Both AP |
| --- | ---: | ---: | ---: | ---: |
| Car | 2,056 | 0.446 | 0.045 | 0.453 |
| Pedestrian | 1,260 | 0.406 | 0.008 | 0.402 |
| Bus | 41 | 0.101 | 0.000 | 0.052 |
| Truck | 122 | 0.055 | 0.000 | 0.042 |
| Traffic cone | 37 | 0.000 | 0.106 | 0.000 |
| Motorcycle | 233 | 0.000 | 0.000 | 0.000 |
| Bicycle | 44 | 0.000 | 0.000 | 0.000 |

`mini_val` has no trailers, construction vehicles or barriers, so those three classes always score 0 and pull the mAP down.

Inference takes 12.8 ms per frame with lidar, 13.9 ms with cameras and 17.8 ms with both (median of 5 passes,
including reading the cached frames and decoding boxes).

### Against published models

| Model | Sensors | mAP | NDS |
| --- | --- | ---: | ---: |
| BEVFusion | both | 0.685 | 0.714 |
| BEVFusion, lidar-only baseline | lidar | 0.647 | 0.693 |
| BEVFusion, camera-only baseline | cameras | 0.356 | 0.412 |
| CenterPoint | lidar | 0.580 | 0.655 |
| This model | both | 0.095 | 0.148 |
| This model | lidar | 0.101 | 0.145 |
| This model | cameras | 0.016 | 0.053 |

The published numbers come from the [BEVFusion](https://github.com/mit-han-lab/bevfusion) (full validation set) and
[CenterPoint](https://github.com/tianweiy/CenterPoint) (test set) repositories. They are not measured on the same frames as
mine, so read this as a sense of scale. Likely reasons for the gap, which I did not test one by one:

- **Data:** those models train on the full nuScenes training set, about 28,000 frames. Mine sees 323.
- **Resolution:** BEVFusion uses 0.075 m lidar cells and 704 × 256 images. Mine uses 0.4 m cells and 200 × 112 images.
- **Size:** mine has 453,164 parameters and starts from random weights.

### Synthetic scenes

One seed, three classes, 200 validation frames, 32 m × 32 m area. NDS and MOTA here come from this repository's own scoring code.

| Trained on | mAP | NDS | MOTA | Occupancy mIoU |
| --- | ---: | ---: | ---: | ---: |
| Lidar | 0.705 | 0.588 | 0.452 | 0.808 |
| Cameras | 0.376 | 0.354 | 0.279 | 0.631 |
| Both | 0.816 | 0.657 | 0.578 | 0.808 |
| Both, tested with lidar only | 0.706 | 0.589 | 0.385 | 0.785 |
| Both, tested with cameras only | 0.069 | 0.155 | 0.000 | 0.202 |

The synthetic results promised more than real data delivered. There, adding cameras raised mAP by 0.11, and the fused model lost
14% without them. The mAP values are not directly comparable: the real test has ten classes, a larger area and fewer
training frames.

## What was checked and what was not

| Checked | Not checked |
| --- | --- |
| Official nuScenes detection and tracking scores, 3 seeds | The full nuScenes dataset, Waymo |
| Sensor removal at test time, on real and synthetic data | Training with sensors randomly removed, which may make the model sturdier |
| Occupancy prediction on synthetic scenes | Occupancy on real data: nuScenes-mini has no labels for it |
| Training on one GPU and on a CPU | Training on several GPUs, although the code has a path for it |

## Run it

Synthetic scenes need no download:

```bash
pip install -e .
make data train eval track    # results/detection_fused.json, tracking_fused.json
make ablation                 # all sensor setups
make test
```

For nuScenes-mini, download `v1.0-mini` from [nuscenes.org](https://www.nuscenes.org/nuscenes#download) into `data/nuscenes`. Then:

```bash
pip install -e ".[nuscenes]"
python scripts/run_nuscenes.py    # trains 9 models, writes results/nuscenes/summary.json
python scripts/time_nuscenes.py   # inference time, with nothing else on the GPU
```

Settings are in [`configs/`](configs/), training logs and scores in [`results/`](results/).

## How it works

1. **Lidar:** points are grouped into vertical columns, and a small PointNet turns each column into features.
2. **Cameras:** a small CNN predicts features and a depth distribution for each pixel, which places them on the same grid
   (Lift-Splat-Shoot).
3. **Fusion:** both maps are projected to the same width and added. A missing sensor adds zeros, so one model covers all setups.
4. **Output:** a center-based head predicts boxes with speed and heading. A second head predicts free, occupied or unknown space.
5. **Tracking:** a Kalman filter predicts where each object moves, and Hungarian matching links the boxes over time.

## Limitations

- 81 validation frames from two drives is a small test, so small differences between setups mean little.
- The model does not predict nuScenes attributes such as "parked". A speed rule fills them in.
- The synthetic scenes are simple boxes on flat ground, with one training seed.

## What I learned

- **Synthetic results can mislead.** Fusion won clearly on my generated scenes and not at all on real drives. I would now try real
  data before drawing a conclusion about a design.
- **Code that has not run on real data does not work yet.** The nuScenes loader had no tests of its own. It had wrong sensor
  transforms, read speed from a field that does not exist, and used the same scenes for training and validation.
- **Small geometry bugs hide in good scores.** Decoded boxes were half a cell off. The synthetic mAP hardly changed when I fixed
  it, but the position error did.
- **A fused model is not automatically a robust one.** Mine leaned on lidar so much that it was useless without it.
- **Check how many cores a container really has.** PyTorch started 96 threads on fewer than 8 cores, and training did not finish
  one epoch until I limited them.

## License

MIT, see [LICENSE](LICENSE).
