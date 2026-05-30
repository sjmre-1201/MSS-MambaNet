
from torch.utils.data import DataLoader
from losses import *
from datasets.disaster_building_dynamic_dataset import *
import sys; sys.path.insert(0, '.')
from models.mss_mambanet import MSSMambaNet
from losses.dynamic_phase_aware_loss import DynamicPhaseAwareLoss
from catalyst.contrib.nn import Lookahead
from catalyst import utils

max_epoch = 60
ignore_index = 254  # building label is 255
train_batch_size = 16
val_batch_size = 16
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "MSSMambaNet-padw-epoch60"
weights_path = "model_weights/disaster_building/MSSMambaNet/{}".format(weights_name)
test_weights_name = "MSSMambaNet-padw-epoch60"
log_name = 'disaster_building/{}'.format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None
gpus = 'auto'
resume_ckpt_path = None

# define the network
net = MSSMambaNet(num_classes=num_classes)

# define the loss -- PADW (Pixel-Aware Dynamic Weighting, Section 2.4)
loss = DynamicPhaseAwareLoss(
    phase_weights={0: 0.8, 1: 1.5, 2: 2.5},
    alpha=0.25,
    gamma=2.0,
    dice_weight=1.0,
    focal_weight=1.0,
    ignore_index=ignore_index,
    num_classes=2,
    building_label=255,
    dynamic_strategy='sqrt'
)
use_aux_loss = True

# define the dataloader
train_dataset = disaster_building_train_dynamic_dataset
val_dataset = disaster_building_val_dynamic_dataset
test_dataset = disaster_building_test_dynamic_dataset

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=4,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=4,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False)

# define the optimizer (Section 3.3: AdamW with cosine annealing)
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch)
