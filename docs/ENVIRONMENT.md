# 环境与依赖

按检测、跟踪和 VQA 任务分别准备运行环境。GPU 推理使用与 PyTorch 相匹配的 CUDA 和驱动；MMDetection 使用配套的 mmengine、mmcv 和 mmdet。

| 任务 | 依赖 |
|---|---|
| 数据划分与切图 | Python、NumPy、OpenCV、PyYAML |
| VQA 构建与可视化 | Pillow；API 辅助生成使用 OpenAI Python SDK |
| Ultralytics 检测 | PyTorch、torchvision、ultralytics |
| MMDetection 检测 | PyTorch、torchvision、mmengine、mmcv、mmdet、SAHI、pycocotools |
| D-FINE | D-FINE 官方实现及其依赖 |
| 跟踪 | BoxMOT、deep-sort-realtime、ReID 权重 |
| HOTA / s-HOTA | TrackEval、NumPy、openpyxl |
| vips 大图处理 | pyvips、libvips |
| Qwen3-VL | PyTorch、transformers、accelerate、Pillow |
| 数据打包与发布 | datasets、pyarrow、Pillow、huggingface_hub、ModelScope SDK |

## 数据工具环境

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy Pillow PyYAML opencv-python
```

API 辅助构建使用自己的模型服务凭据。配置方式见 [VQA 文档](../vqa/README.md)。

## 模型与权重

检测器配置位于 `toolkits/baseline/configs/`，D-FINE 自定义配置位于 `toolkits/baseline/D-FINE/configs/`。将检测器 checkpoint 放到相应运行配置指定的路径；跟踪器使用对应 ReID 权重。Qwen3-VL 评测通过 `--model` 指定本地模型目录。

## 实验设置

主跟踪实验设置为 Car 类、P = 2 s、五条测试序列，采用 TrackEval combined 聚合。StrongSORT 使用默认 sparse optical flow，其他三种跟踪器不加外部 CMC。

完整任务定义、20 个检测器和 12 个 VLM 的列表见 [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)。
