# Qwen3-VL 分辨率评测

[VQA](../../README.md) · [实验协议](../../../REPRODUCIBILITY.md)

本目录提供 Qwen3-VL-8B-Instruct 的图像准备、模型评测和运行监测。评测采用多项选择准确率，记录逐题预测与逐题型结果。

## 程序

| 文件 | 内容 |
|---|---|
| `source/prepare.py` | 图像缩放与配套问题准备 |
| `source/evaluate.py` | 模型推理、候选选择与结果汇总 |
| `source/supervise.py` | 运行监测和完成检查 |

## 图像与坐标

原始图像为 12,768 × 9,564。使用 Pillow LANCZOS 进行 2× 和 4× 降采样，尺寸分别为 6,384 × 4,782 和 3,192 × 2,391，保存为无损 PNG。题干、选项与 reference_bbox 中的像素框随图像同比例缩放。

模型处理器使用预训练像素设置，评测记录实际 image_grid_thw、视觉 token 数及有效图像尺寸。多图输入保持题目中的 Image 1/2/3 顺序。

## 模型评测

评测通过本地模型目录加载 Qwen3-VL-8B-Instruct，使用 bf16 和 SDPA。候选选择对 A/B/C/D 字母对应 token 的下一 token 概率质量求和，并选择概率质量最大的候选。输出包括题目 ID、题型、预测、正确性、推理时间和图像处理信息。

## 运行

数据工作区使用 `ROOT/final/json/all_questions_merged.jsonl` 和 `ROOT/dataset/...`。在仓库根目录执行：

```bash
RUN=/path/to/qwen3vl_resolution_run
ROOT=/path/to/HARD_workspace
MODEL=/path/to/Qwen3-VL-8B-Instruct
mkdir -p "$RUN/source"
cp vqa/evaluation/qwen3vl_2x4x/source/prepare.py "$RUN/source/"
cp vqa/evaluation/qwen3vl_2x4x/source/evaluate.py "$RUN/source/"
python "$RUN/source/prepare.py" --root "$ROOT" --out "$RUN" --workers 8
python "$RUN/source/evaluate.py" --out "$RUN" --model "$MODEL"
```

prepare 生成各分辨率的问题文件与图像；evaluate 将逐题结果写入对应 JSONL，并更新 `summary.json`。结果按分辨率、题型和总体准确率汇总。
