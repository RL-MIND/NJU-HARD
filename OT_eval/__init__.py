"""
OT_eval —— 无人机大图目标检测+跟踪的即插即用测评框架。

三个可替换接口（见 core/interfaces.py）：
  1. BasePipeline —— 全图推理策略（切块/合并/计时）
  2. BaseDetector —— 检测器后端
  3. BaseTracker  —— 跟踪器
配置见 configs/experiment.yaml，入口见 run_eval.py / runner.py。

与 OT_track_baseline 同级、不改动其任何代码；产物磁盘布局与之互通。
"""

__version__ = "0.1.0"
