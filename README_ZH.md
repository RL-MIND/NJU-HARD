# HARD：无人机广域时空场景感知

**Understanding Dynamic Scenes at Gigapixel Scale: Wide-Area Spatio-Temporal Perception from UAVs**

[English](README.md) · [数据](docs/DATA.md) · [实验复现](REPRODUCIBILITY.md) · [VQA](vqa/README.md)

HARD 的全称为 **ultra-High-resolution Airborne Remote-sensing Dataset**，面向**广域时空场景理解（WSTU）**，同时提供广域覆盖、目标细节和时间连续性。三个标注层级分别支持目标检测、多目标跟踪和场景级视觉问答。

论文提出 **streaming-HOTA（s-HOTA）**：在每个评测时刻，将当前真值与该时刻已经可用的最新预测配对，从而评价处理延迟对跟踪系统的影响。

## 数据集概览

| 项目 | HARD |
|---|---|
| 图像与序列 | 3,549 帧、21 条时间有序序列 |
| 单帧分辨率 | 12,768 × 9,564，约 122 MP |
| 采集范围 | 两个地理上不同的地点，飞行高度 50–355 m |
| 四种飞行模式 | linear-nadir、linear-oblique、stationary-gaze、orbit-gaze |
| 目标标注 | 138,830 个边界框，包含序列内实例身份 |
| 四类目标 | 行人、汽车、公交车、卡车 |
| 场景级 VQA | 1,565 条问答，八种题型 |
| 基线规模 | 20 个检测器、4 个跟踪器、12 个视觉语言模型 |

## 三个任务层级

- **Level 1：目标检测。** 在全分辨率广域图像中定位并分类目标，报告各类及平均 AP50、AP50:95。
- **Level 2：多目标跟踪。** 关联跨帧实例，使用 offline HOTA 和考虑延迟的 s-HOTA 评价。
- **Level 3：场景级 VQA。** 通过多项选择题评价单帧感知、区域理解与时序目标推理。

## 使用入口

| 内容 | 位置 |
|---|---|
| 数据获取、标注格式与目录布局 | [DATA.md](docs/DATA.md) |
| 任务依赖 | [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| 数据划分与评测协议 | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) |
| 数据切图与检测基线 | `toolkits/` |
| 检测、跟踪与 s-HOTA | [跟踪流水线](OT_track_baseline/pipeline/streaming_hota/README.md) |
| 模块化检测/跟踪评测框架 | [OT_eval](OT_eval/README.md) |
| VQA 构建、校验、可视化与评测 | [VQA](vqa/README.md) |

公开数据通过 Hugging Face 和 ModelScope 提供，数据入口见 [DATA.md](docs/DATA.md)。HARD 是论文基准名称，NJU-HARD 等名称用于各任务的数据发布包。

## 引用

使用 HARD 开展研究时，请引用 **Understanding Dynamic Scenes at Gigapixel Scale: Wide-Area Spatio-Temporal Perception from UAVs**。
