"""导入即触发 @register_detector 注册。后端第三方库（ultralytics/mmdet）均惰性 import。"""
from . import ultralytics_det  # noqa: F401
from . import mmdet_det  # noqa: F401
