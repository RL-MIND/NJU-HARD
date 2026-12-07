"""
Cascade R-CNN R50-FPN — HRAD baseline
"""
_base_ = ['mmdet::cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py']

default_scope = 'mmdet'

# ── Dataset ───────────────────────────────────────────────────────────────────
NUM_CLASSES = 4
data_root   = '/path/to/dataset/build_output_v2/'

METAINFO = dict(
    classes=('pedestrian', 'car', 'bus', 'truck'),
    palette=[(220, 20, 60), (0, 0, 142), (0, 60, 100), (0, 0, 70)],
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=False),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PackDetInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs'),
]

train_dataloader = dict(
    batch_size=2,   # 2/GPU × 4 GPU = 8 total; LR auto-scaled from base_batch_size=16
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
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
    roi_head=dict(
        bbox_head=[
            dict(type='Shared2FCBBoxHead', num_classes=NUM_CLASSES),
            dict(type='Shared2FCBBoxHead', num_classes=NUM_CLASSES),
            dict(type='Shared2FCBBoxHead', num_classes=NUM_CLASSES),
        ],
    ),
)

# ── Schedule ──────────────────────────────────────────────────────────────────
max_epochs = 20

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR', by_epoch=True, begin=0, end=max_epochs, eta_min=1e-5),
]

auto_scale_lr = dict(enable=True, base_batch_size=16)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3,
                    save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
)

fp16 = dict(loss_scale='dynamic')

# COCO 预训练权重：load_from 会自动跳过 num_classes 不匹配的分类头，其余权重全部载入
load_from = '/path/to/project/HRAD-Dataset/toolkits/baseline/checkpoints/cascade_rcnn_r50_fpn_1x_coco_20200316-3dc56deb.pth'
