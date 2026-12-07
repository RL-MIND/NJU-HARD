# OT_eval：模块化检测与跟踪评测

[实验协议](../REPRODUCIBILITY.md) · [数据](../docs/DATA.md) · [依赖](../docs/ENVIRONMENT.md)

`OT_eval` 通过可组合的 Pipeline、Detector 和 Tracker 组织 HARD 的检测、跟踪和评测流程。

## 组件

| 组件 | 职责 | 实现 |
|---|---|---|
| BasePipeline | 全帧切块、批调度、跨块合并和计时 | sliding_window、sahi_merge、vips_streaming |
| BaseDetector | 对图块推理并返回统一检测结果 | Ultralytics、MMDetection |
| BaseTracker | 逐帧关联并输出按类别组织的轨迹 | ByteTrack、DeepSORT、StrongSORT、Deep-OC-SORT 适配 |
| Evaluation | 构造流式配对并调用 TrackEval | HOTA、s-HOTA、多序列 combined |

```text
原图 -> Pipeline + Detector -> detect_result/
检测结果 + 原图 -> Tracker -> OT_result_streaming/
轨迹 + GT + 逐帧延迟 -> Evaluation -> Excel
```

实现分别位于 `core/`、`pipelines/`、`detectors/`、`trackers/`、`evaluation/`；运行入口为 `run_eval.py`，实验设置从 YAML 读取。

## 运行

在仓库根目录执行，将数据、checkpoint 和 GT 准备到本地配置指定的位置：

```bash
python -m OT_eval.run_eval --config OT_eval/configs/experiment.yaml \
  --set paths.baseline_root=/path/to/project/OT_track_baseline \
  --set paths.frames_root=/path/to/dataset \
  --set paths.toolkits_root=/path/to/project/toolkits \
  --only-detectors yolov8n --only-trackers bytetrack \
  --only-seqs SceneC-2
```

`run.executor=inprocess` 使用进程内组件；`subprocess` 调用相应检测和跟踪脚本。可通过 `--only-detectors`、`--only-trackers`、`--only-seqs` 选择运行组合，通过 `--set` 覆盖单项配置。

## 评测协议

HARD 检测与跟踪使用 pedestrian/car/bus/truck 四类，原始类别 ID 为 `0/2/5/7`。论文跟踪主实验针对 Car，采用五条测试序列、P = 2 s 和 TrackEval combined 聚合。

s-HOTA 根据逐帧处理延迟构造预测的可用性时间轴，在每个评测时刻选择已可用的最新预测。首次输出前的 warm-up 时刻不计分，同一预测可以在后续时刻保持。论文主协议和公式见 [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)。

## 扩展

新组件实现 `core/interfaces.py` 中的接口，并通过 `core/registry.py` 注册。导入对应组件后，可由 YAML 按名称引用。Detector 返回原始类别 ID，Pipeline 分别记录 load、tile、infer 和 nms 时间，Tracker 输出 MOT 格式轨迹。
