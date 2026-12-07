# HARD streaming-HOTA 评测

[实验协议](../../../REPRODUCIBILITY.md) · [数据](../../../docs/DATA.md) · [环境](../../../docs/ENVIRONMENT.md)

## 评测任务

HARD 将 20 个检测器分别与 ByteTrack、DeepSORT、StrongSORT、Deep-OC-SORT 组合，评价 80 条检测与跟踪流水线。主实验针对 Car 类，在五条测试序列上采用 P = 2 s，报告 offline HOTA、s-HOTA、分数差及端到端延迟，跨序列使用 TrackEval combined 聚合。

StrongSORT 保留默认 sparse-optical-flow CMC，其余三种跟踪器不加外部 CMC。

## streaming-HOTA 协议

端到端逐帧延迟包含 loading、tiling、detection、fusion/NMS 和 association：

```text
Δt_t = t_load,t + t_tile,t + t_det,t + t_nms,t + t_assoc,t
k_t  = max(1, ceil(Δt_t / P))
φ(τ) = max { s : 1 <= s <= τ, s + k_s <= τ }
```

在评测时刻 τ，将当前 GT 与 φ(τ) 对应的最新可用预测配对。默认使用零阶保持，保留预测的框与身份。首次输出可用前的 warm-up 时刻不参与评分；序列尾部继续使用已经可用的最近预测。

每帧到达时即开始处理，K 个完整机器副本满足 `K >= ceil(max_t Δt_t / P)`，使各帧无需排队。最小一帧延迟对应一帧滞后的 offline HOTA。

## 程序入口

| 程序 | 用途 |
|---|---|
| `run_streaming_hota.py` | 编排检测、跟踪、逐帧延迟与多序列评测 |
| `streaming_eval.py` | 构造可用性时间轴、流式 MOT 配对并调用 TrackEval |
| `run_cmc_ablation.py` | CMC 消融 |
| `sweep_overlap.sh` | overlap 实验 |
| `sweep_streaming_hota.sh` | 流式评测参数实验 |

检测脚本位于上级目录 `detect_script*.py`，跟踪器适配位于 `../OT/`。权重路径相对 `--toolkits_root`，原始帧相对 `--frames_root`；GT 放在 `--baseline_root/GT_OT/`。

## 测试序列

| 内部名称 | 相对 frames_root 的路径 | 帧数 |
|---|---|---:|
| SceneC-2 | SceneC/images/2 | 153 |
| SceneC-3 | SceneC/images/3 | 203 |
| SceneC-4 | SceneC/images/4 | 201 |
| UAV-base-4 | UAV-Base-1.14-full/images/4 | 113 |
| UAV-base-6 | UAV-Base-1.14-full/images/6 | 273 |

## 示例运行

在仓库根目录执行。下面分别展示 YOLOv8n 与 StrongSORT、其他三种跟踪器的组合：

```bash
CUDA_VISIBLE_DEVICES=0 python OT_track_baseline/pipeline/streaming_hota/run_streaming_hota.py \
  --baseline_root /path/to/project/OT_track_baseline \
  --frames_root /path/to/dataset --toolkits_root /path/to/project/toolkits \
  --only_detectors yolov8n --only_trackers strong_sort --only_cmc sof \
  --P 2 --overlap 100 --device cuda:0 \
  --output_xlsx /path/to/results/strongsort.xlsx

CUDA_VISIBLE_DEVICES=0 python OT_track_baseline/pipeline/streaming_hota/run_streaming_hota.py \
  --baseline_root /path/to/project/OT_track_baseline \
  --frames_root /path/to/dataset --toolkits_root /path/to/project/toolkits \
  --only_detectors yolov8n --only_trackers bytetrack,deepsort,deep_oc_sort --only_cmc none \
  --P 2 --overlap 100 --device cuda:0 \
  --output_xlsx /path/to/results/other_trackers.xlsx
```

`CUDA_VISIBLE_DEVICES` 选择物理 GPU，`--device cuda:0` 表示进程内逻辑索引。Car 类结果位于 `class_2` sheet，跨序列结果为 `COMBINED` 行。

## 常用参数

| 参数 | 用途 |
|---|---|
| `--only_detectors` | 逗号分隔的检测器名称 |
| `--only_trackers` | 逗号分隔的跟踪器名称 |
| `--only_cmc` | CMC 设置 |
| `--only_seqs` | 逗号分隔的测试序列名称 |
| `--P` | 帧间隔，主实验为 2 s |
| `--overlap` / `--patch_size` | 推理切块重叠与图块边长 |
| `--skip_detect` / `--skip_track` | 读取相应检测或轨迹结果 |
| `--tau_budget` | 指定可用性预算 |
| `--ot_result_dirname` / `--scores_dirname` | 指定实验输出目录 |

## 结果布局

```text
OT_track_baseline/
├── detect_result/ov100/<detector>/<sequence>/
│   ├── <frame>.txt
│   └── _detect_timing.csv
├── OT_result_streaming/ov100/<detector>/<tracker>_<cmc>/<sequence>/
│   ├── <class>/result.txt
│   └── _track_timing.csv
├── streaming_hota_scores/ov100/<combination>/
└── streaming_hota_results.xlsx
```

检测 TXT 每行记录 `class_id score x1 y1 x2 y2`，轨迹与 GT 采用 MOT 格式。评测生成逐帧延迟、时间轴和各组合的分数。

`warmup_count` 表示首次可用输出前的评测时刻数，`discarded_tail_count` 表示序列结束前尚不可用的源帧输出数，`budget_dropped_count` 表示超过指定预算的源输出数。
