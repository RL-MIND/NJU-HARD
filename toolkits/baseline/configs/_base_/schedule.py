# HRAD shared training schedule (MMDetection 3.x)
# 20-epoch cosine-annealing schedule, suitable for pre-cut 640×640 patches.

max_epochs = 20

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg   = dict(type='ValLoop')
test_cfg  = dict(type='TestLoop')

# SGD with warmup + cosine decay
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2),
)

param_scheduler = [
    dict(type='LinearLR',
         start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='CosineAnnealingLR',
         by_epoch=True, begin=0, end=max_epochs, eta_min=1e-5),
]

# Auto-scale LR: base is batch=16
auto_scale_lr = dict(enable=True, base_batch_size=16)

# Checkpoint
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3,
                    save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
)
