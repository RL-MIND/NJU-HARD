"""
CenterNet R18 — HRAD baseline
Patches are pre-cropped 640×640, so the random-crop-pad pipeline
from the base config is replaced with a simple Resize.
"""
_base_ = ['mmdet::centernet/centernet_r18_8xb16-crop512-140e_coco.py']

default_scope = 'mmdet'

# SetBorderMeta 在 centernet_utils.py 中定义，通过 custom_imports 加载。
# 训练脚本需将 baseline/ 目录加入 PYTHONPATH（见 train_centernet.sh）。
custom_imports = dict(imports=['centernet_utils'], allow_failed_imports=False)

# ── Dataset ───────────────────────────────────────────────────────────────────
NUM_CLASSES = 4
data_root   = '/path/to/dataset/build_output_v2/'

METAINFO = dict(
    classes=('pedestrian', 'car', 'bus', 'truck'),
    palette=[(220, 20, 60), (0, 0, 142), (0, 60, 100), (0, 0, 70)],
)

train_pipeline = [
    dict(type='LoadImageFromFile', color_type='color'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='SetBorderMeta'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'border'),
    ),
]

val_pipeline = [
    dict(type='LoadImageFromFile', color_type='color'),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='SetBorderMeta'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'border'),
    ),
]

train_dataloader = dict(
    batch_size=8,   # 8/GPU × 4 GPU = 32 total; LR auto-scaled from base_batch_size=64
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        _delete_=True,
        type='CocoDataset',
        data_root=data_root,
        metainfo=METAINFO,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=1),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        metainfo=METAINFO,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/val/'),
        pipeline=val_pipeline,
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric='bbox',
    format_only=False,
)
test_evaluator = val_evaluator

# ── Model ─────────────────────────────────────────────────────────────────────
model = dict(
    bbox_head=dict(num_classes=NUM_CLASSES),
)

# ── Schedule ──────────────────────────────────────────────────────────────────
max_epochs = 20

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='Adam', lr=5e-4, weight_decay=1e-4),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', by_epoch=True, begin=0, end=max_epochs, eta_min=1e-6),
]

auto_scale_lr = dict(enable=True, base_batch_size=64)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3,
                    save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
)

fp16 = dict(loss_scale='dynamic')

# COCO 预训练权重：load_from 会自动跳过 num_classes 不匹配的分类头，其余权重全部载入
load_from = '/path/to/project/HRAD-Dataset/toolkits/baseline/checkpoints/centernet_resnet18_140e_coco_20210705_093630-bb5b3bf7.pth'
