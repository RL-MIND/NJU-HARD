"""
core/registry.py
================
名字 → 构造器 的三张注册表 + 装饰器。

用法：
    @register_detector("yolo")
    class UltralyticsDetector(BaseDetector): ...

    det = build_detector("yolo", ckpt="...", ...)

YAML 里通过 `type: yolo` 之类的字段选后端，其余键作为 kwargs 透传给构造函数。
新增后端只需写一个类 + 一行装饰器，无需改动编排代码。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Type

_DETECTORS: Dict[str, Type] = {}
_PIPELINES: Dict[str, Type] = {}
_TRACKERS: Dict[str, Type] = {}


def _make_register(table: Dict[str, Type]) -> Callable:
    def deco(name: str):
        def wrap(cls):
            key = name.lower()
            if key in table:
                raise KeyError(f"重复注册: {key} (已存在 {table[key]})")
            table[key] = cls
            return cls
        return wrap
    return deco


register_detector = _make_register(_DETECTORS)
register_pipeline = _make_register(_PIPELINES)
register_tracker = _make_register(_TRACKERS)


def _build(table: Dict[str, Type], kind: str, name: str, **kwargs) -> Any:
    key = (name or "").lower()
    if key not in table:
        raise KeyError(
            f"未注册的 {kind}: {name!r}。已注册: {sorted(table.keys())}"
        )
    return table[key](**kwargs)


def build_detector(type_name: str, **kwargs):
    return _build(_DETECTORS, "detector", type_name, **kwargs)


def build_pipeline(type_name: str, **kwargs):
    return _build(_PIPELINES, "pipeline", type_name, **kwargs)


def build_tracker(type_name: str, **kwargs):
    return _build(_TRACKERS, "tracker", type_name, **kwargs)


def registered() -> Dict[str, list]:
    return {
        "detectors": sorted(_DETECTORS.keys()),
        "pipelines": sorted(_PIPELINES.keys()),
        "trackers": sorted(_TRACKERS.keys()),
    }
