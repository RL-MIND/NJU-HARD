# HARD 实验复现

## 数据集与标注

HARD 面向广域时空场景理解（WSTU），包含 3,549 帧、21 条时间有序序列，统一分辨率为 12,768 × 9,564（约 122 MP）。数据采集覆盖两个地点、50–355 m 飞行高度，以及 linear-nadir、linear-oblique、stationary-gaze、orbit-gaze 四种飞行模式。

检测与跟踪共享 138,830 个目标标注。每个原始标签为：

```text
class_id instance_id cx cy width height
```

框使用归一化中心点与宽高。Level 1 使用类别和框，Level 2 同时使用序列内实例身份。

| 类别 | 原始类别 ID | 标注量 |
|---|---:|---:|
| pedestrian | 0 | 27,711 |
| car | 2 | 103,361 |
| bus | 5 | 4,033 |
| truck | 7 | 3,725 |

场景级 VQA 包含 1,565 条问答，覆盖八种题型和单帧感知、区域理解、时序目标推理三个能力层级。构建过程结合框与实例轨迹监督、GPT-5.5 辅助生成和四位专家审核。

## 数据划分与切图

五条完整序列作为测试集，其余序列用于训练和验证。序列划分如下，对应配置为 `toolkits/split_config_v3.yaml`。

| 划分 | UAV-Base-1.13-full | UAV-Base-1.14-full | SceneC | 序列数 | 标注量 |
|---|---|---|---|---:|---:|
| train | 1,2,3,4,5 | 1,2,5,8,9 | 1,5,6 | 13 | 89,148 |
| val | 6 | 3,7 | — | 3 | 15,820 |
| test | — | 4,6 | 2,3,4 | 5 | 33,862 |

训练与验证图像切为 640 × 640 图块，重叠 100 px，步长 540 px，裁切框面积保留阈值为 70%。测试使用原始全分辨率图像。配置中的训练 gap 与推理 overlap 分别控制各自阶段。

数据组织见 [DATA.md](docs/DATA.md)。在本地配置中设置数据根目录后，可预览划分：

```bash
python toolkits/build_dataset.py --config /path/to/local_split.yaml --dry-run
```

## Level 1：目标检测

按照 COCO 协议报告 pedestrian、car、bus、truck 四类的 AP50、AP50:95 及均值。论文评测 20 个检测器：

| 系列 | 检测器 |
|---|---|
| Two-stage | Faster R-CNN、Cascade R-CNN |
| One-stage | RetinaNet、CenterNet、YOLOv5s/m/l、YOLOv8n/m/l、YOLO11n/m/l、YOLO26n/m/l |
| Transformer-based | DINO、RT-DETR、D-FINE-N、D-FINE-L |

Infer 表示净模型前向时间，Total 表示端到端单帧延迟，单位为秒。检测流水线包括大图加载、切块、图块推理和跨块合并。训练与检测工具位于 `toolkits/baseline/`。

## Level 2：多目标跟踪

20 个检测器分别与 ByteTrack、DeepSORT、StrongSORT、Deep-OC-SORT 组合，形成 80 条流水线。跟踪器采用官方默认超参数；StrongSORT 保留默认 sparse-optical-flow CMC，其余三种不加外部 CMC。

主实验针对 Car 类，在五条测试序列上采用 P = 2 s，报告 offline HOTA、streaming-HOTA、两者的分数差和端到端延迟。跨序列使用 TrackEval combined 聚合。

| 测试序列 | 帧数 |
|---|---:|
| SceneC-2 | 153 |
| SceneC-3 | 203 |
| SceneC-4 | 201 |
| UAV-base-4 | 113 |
| UAV-base-6 | 273 |

运行入口、结果布局和常用参数见 [跟踪流水线](OT_track_baseline/pipeline/streaming_hota/README.md)。

## streaming-HOTA

单帧端到端延迟包含加载、切块、检测、合并和关联：

```text
Δt_t = t_load,t + t_tile,t + t_det,t + t_nms,t + t_assoc,t
k_t  = max(1, ceil(Δt_t / P))
```

源帧 t 的预测在 t + k_t 时可用。在评测时刻 τ，选取已经可用的最新源帧：

```text
φ(τ) = max { s : 1 <= s <= τ, s + k_s <= τ }
```

将当前 GT 与该预测配对，并在这一配对上计算 HOTA。默认使用零阶保持：同一预测可以服务多个后续评测时刻，保留其框坐标和 track ID。

默认可用性策略使每帧到达时即开始处理。部署使用 K 个完整机器副本，满足 `K >= ceil(max_t Δt_t / P)`，使各帧处理不排队。每个 worker 独立处理一帧，单机隔离测量的延迟用于相应可用性时间轴。

首次预测可用前的 warm-up 时刻不参与评分。序列尾部继续使用最新可用预测。所有输出都在一个帧间隔内完成时，该策略对应一帧滞后的 offline HOTA。

HOTA 在定位阈值上聚合检测准确性 DetA 与关联准确性 AssA 的几何均值。按序列生成时间轴后，使用 TrackEval combined 汇总测试序列。

## Level 3：场景级 VQA

以逐题型及总体多项选择准确率评价 12 个零样本视觉语言模型：

| 类型 | 模型 |
|---|---|
| 遥感专用 | EarthDial |
| 开源通用 | InternVL2.5-4B、InternVL3-8B、MiniCPM-V-2.6、Phi-3.5-Vision、Qwen2.5-VL-7B、Qwen3-VL-8B |
| 闭源 API | GPT-4o、GPT-5.5、Claude Sonnet 4.5、Grok-4、Gemini 3.1 Pro |

八种题型为 classification、counting、property、spatial relation、special detection、region understanding、FindIt 和 Relocate。跨帧题保留 Image 1/2/3 的顺序。

VQA 构建、后处理、校验和评测入口见 [VQA 文档](vqa/README.md)。
