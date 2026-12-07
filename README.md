# HARD: Wide-Area Spatio-Temporal Perception from UAVs

**Understanding Dynamic Scenes at Gigapixel Scale: Wide-Area Spatio-Temporal Perception from UAVs**

[中文](README_ZH.md) · [Data](docs/DATA.md) · [Reproducibility](REPRODUCIBILITY.md) · [VQA](vqa/README.md)

HARD, the **ultra-High-resolution Airborne Remote-sensing Dataset**, is a benchmark for **Wide-area Spatio-temporal Scene Understanding (WSTU)**. It brings together wide-area coverage, per-target resolution, and temporal continuity, with annotations for object detection, multi-object tracking, and scene-level visual question answering.

We introduce **streaming-HOTA (s-HOTA)** to evaluate tracking with processing latency: at every evaluation instant, the metric pairs the current ground truth with the most recent prediction available at that instant.

## Benchmark at a glance

| Item | HARD |
|---|---|
| Images and sequences | 3,549 frames across 21 temporally ordered sequences |
| Image resolution | 12,768 × 9,564 pixels, approximately 122 MP |
| Acquisition | Two geographically distinct sites; flight altitudes of 50–355 m |
| Flight modes | Linear-nadir, linear-oblique, stationary-gaze, orbit-gaze |
| Object annotations | 138,830 bounding boxes with sequence-local instance identities |
| Object classes | Pedestrian, car, bus, truck |
| Scene-level VQA | 1,565 question–answer pairs across eight question types |
| Baselines | 20 detectors, 4 trackers, 12 vision-language models |

## Tasks

- **Level 1 — Object detection:** localize and classify targets in full-resolution wide-area frames; report per-class and mean AP50 and AP50:95.
- **Level 2 — Multi-object tracking:** associate instances across frames; evaluate offline HOTA and latency-aware s-HOTA.
- **Level 3 — Scene-level VQA:** answer multiple-choice questions spanning single-frame perception, region understanding, and temporal target reasoning.

## Data

| Package | Hugging Face | ModelScope |
|---|---|---|
| Detection | [NJU-HARD-Detection](https://huggingface.co/datasets/RL-MIND/NJU-HARD-Detection) | [NJU-HARD-Detection](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD-Detection) |
| Tracking | [NJU-HARD-Tracking](https://huggingface.co/datasets/RL-MIND/NJU-HARD-Tracking) | [NJU-HARD-Tracking](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD-Tracking) |
| VQA, deduplicated images | [NJU-HARD](https://huggingface.co/datasets/RL-MIND/NJU-HARD) | [NJU-HARD](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD) |
| VQA, per-question images | [HARD-VQA](https://huggingface.co/datasets/RL-MIND/HARD-VQA) | [HARD-VQA](https://www.modelscope.cn/datasets/KAIWANG/HARD-VQA) |

See [data organization](docs/DATA.md) for annotation formats, sequence splits, and local directory layout.

## Code structure

```text
.
├── REPRODUCIBILITY.md              # Benchmark and evaluation protocol
├── docs/
│   ├── DATA.md                    # Data access, formats, and directory layout
│   └── ENVIRONMENT.md             # Dependencies by task
├── toolkits/                      # Dataset splits, tiling, detection baselines
├── OT_track_baseline/pipeline/
│   ├── detect_script*.py           # Full-frame tiled detection
│   ├── OT/                        # Tracker adapters
│   └── streaming_hota/             # Streaming schedule and HOTA evaluation
├── OT_eval/                       # Modular detection and tracking framework
└── vqa/
    ├── prompt_code/                # Question generation and postprocessing
    ├── check/code/                 # Annotation validation and visualization
    ├── final/code/                 # Question merging
    ├── evaluation/qwen3vl_2x4x/    # Qwen3-VL resolution evaluation
    └── data_tools/                 # Data packaging, publication, and validation
```

## Getting started

1. Prepare the task dependencies in [ENVIRONMENT.md](docs/ENVIRONMENT.md).
2. Organize the data using [DATA.md](docs/DATA.md).
3. Follow the [reproduction protocol](REPRODUCIBILITY.md) and the task guides: [tracking](OT_track_baseline/pipeline/streaming_hota/README.md), [modular evaluation](OT_eval/README.md), and [VQA](vqa/README.md).

## Citation

If you use HARD in your research, please cite **Understanding Dynamic Scenes at Gigapixel Scale: Wide-Area Spatio-Temporal Perception from UAVs**.
