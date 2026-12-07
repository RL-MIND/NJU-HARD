"""
centernet_utils.py — CenterNet 辅助 transform + head 补丁

此模块通过 centernet.py 的 custom_imports 自动加载，做两件事：
1. 注册 SetBorderMeta transform（pipeline 路径）
2. Monkey-patch CenterNetHead._predict_by_feat_single（兜底路径）

双保险确保无论 inference_detector 实际走哪条 pipeline，
img_meta 里都有 border。
其他模型不受影响（monkey-patch 只针对 CenterNetHead）。
"""
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


# ── 1. Transform（pipeline 路径）────────────────────────────────────────────

@TRANSFORMS.register_module(force=True)
class SetBorderMeta(BaseTransform):
    """
    CenterNet head 的 predict 逻辑依赖 img_meta['border']，
    该字段本应由 RandomCenterCropPad 写入。
    我们用 Resize 替代了 RandomCenterCropPad（patch 已裁好），
    因此手动写入 border=[0,0,0,0]（无边距），head 减去后坐标不变。
    """
    def transform(self, results: dict) -> dict:
        results['border'] = [0, 0, 0, 0]
        return results


# ── 2. Head monkey-patch（兜底路径）─────────────────────────────────────────
# 应对 inference_detector 走了 base config 的 test pipeline 而不含 SetBorderMeta 的情况。
# 使用 *args/**kwargs，兼容含/不含 cfg 参数的不同版本 mmdetection。

from mmdet.models.dense_heads.centernet_head import CenterNetHead  # noqa: E402

_orig_predict_by_feat_single = CenterNetHead._predict_by_feat_single


def _safe_predict_by_feat_single(self, *args, **kwargs):
    """
    包装原始方法，在 img_meta 缺少 border 时自动注入 [0,0,0,0]，
    避免 KeyError: 'border'。border=[0,0,0,0] 等价于无边距，坐标不变。
    使用 *args/**kwargs 兼容不同版本 mmdetection（含/不含 cfg 参数均可）。
    img_meta 是第 4 个位置参数（index 3）。
    """
    # img_meta 是第 4 个位置参数（center_heatmap_pred, wh_pred, offset_pred, img_meta）
    if len(args) >= 4 and 'border' not in args[3]:
        args = list(args)
        args[3] = dict(args[3])            # shallow copy，不污染原始对象
        args[3]['border'] = [0, 0, 0, 0]
        args = tuple(args)
    elif 'img_meta' in kwargs and 'border' not in kwargs['img_meta']:
        kwargs['img_meta'] = dict(kwargs['img_meta'])
        kwargs['img_meta']['border'] = [0, 0, 0, 0]

    return _orig_predict_by_feat_single(self, *args, **kwargs)


CenterNetHead._predict_by_feat_single = _safe_predict_by_feat_single
