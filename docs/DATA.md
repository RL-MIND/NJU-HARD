# HARD 数据

[首页](../README.md) · [实验复现](../REPRODUCIBILITY.md)

## 数据获取

| 任务 / 数据包 | Hugging Face | ModelScope |
|---|---|---|
| 检测 | [RL-MIND/NJU-HARD-Detection](https://huggingface.co/datasets/RL-MIND/NJU-HARD-Detection) | [KAIWANG/NJU-HARD-Detection](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD-Detection) |
| 跟踪 | [RL-MIND/NJU-HARD-Tracking](https://huggingface.co/datasets/RL-MIND/NJU-HARD-Tracking) | [KAIWANG/NJU-HARD-Tracking](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD-Tracking) |
| VQA，去重原图 | [RL-MIND/NJU-HARD](https://huggingface.co/datasets/RL-MIND/NJU-HARD) | [KAIWANG/NJU-HARD](https://www.modelscope.cn/datasets/KAIWANG/NJU-HARD) |
| VQA，逐题图像 | [RL-MIND/HARD-VQA](https://huggingface.co/datasets/RL-MIND/HARD-VQA) | [KAIWANG/HARD-VQA](https://www.modelscope.cn/datasets/KAIWANG/HARD-VQA) |

HARD 包含 21 条时间有序序列、3,549 帧，统一分辨率为 12,768 × 9,564。138,830 个目标框覆盖 pedestrian、car、bus、truck 四类，包含序列内实例身份；场景级 VQA 包含 1,565 条问答、八种题型。

## 本地目录

将检测和跟踪数据组织为以下结构：

```text
DATA_ROOT/
├── UAV-Base-1.13-full/
│   ├── images/<sequence>/<frame>.jpg
│   └── labels/<sequence>/<frame>.txt
├── UAV-Base-1.14-full/
│   ├── images/<sequence>/<frame>.jpg
│   └── labels/<sequence>/<frame>.txt
└── SceneC/
    ├── images/<sequence>/<frame>.jpg
    └── labels/<sequence>/<frame>.txt
```

VQA 构建目录与检测/跟踪目录的子集名称对应如下：

| 检测 / 跟踪 | VQA |
|---|---|
| `UAV-Base-1.13-full` | `UAV-BASE-13` |
| `UAV-Base-1.14-full` | `UAV-BASE-14` |
| `SceneC` | `NJU-xianlin` |

可通过目录别名或软链接为两类工具提供对应的数据路径。序列号、原始文件名和时间顺序保持一致。

## 标注格式

原始 TXT 每行为：

```text
class_id instance_id cx cy width height
```

坐标为归一化中心点和宽高。四个原始类别 ID 为 `0/2/5/7`，分别对应 pedestrian/car/bus/truck。Level 1 使用类别与框，Level 2 同时使用实例身份。

训练切图输出采用五字段检测标签 `class_id cx cy width height`。跟踪评测使用按类别组织的 MOT 格式 GT 和预测轨迹。准备好 `OT_track_baseline/GT_OT/` 后，将原始帧、权重及 GT 路径传给评测入口。

## 序列划分

训练、验证和测试按完整序列划分。五条测试序列为 `SceneC-2`、`SceneC-3`、`SceneC-4`、`UAV-base-4`、`UAV-base-6`。详细分配见 [复现说明](../REPRODUCIBILITY.md) 和 `toolkits/split_config_v3.yaml`。

## VQA 图像与问题

VQA 包含单图、双图和三图问题。去重数据包使用有序 image_ids 引用原图；原始 JSONL 通过 `image` 或 `image_1/image_2/image_3` 记录图像路径。输入模型时保持题目中的图像顺序。

像素框采用对应输入图像的坐标系。缩放图像时，同时缩放题干、候选项与 reference_bbox 中的框坐标。平台 preview 提供缩略图浏览，完整评测使用相应原图数据。

## 隐私

论文中的采集几何不保留可分辨的人脸或车牌信息。发布标注包含目标类别、边界框和序列内身份，不包含生物特征、人口属性或跨场景身份标签。
