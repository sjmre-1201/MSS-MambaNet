
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from tools.cfg import py2cfg
import os
import torch
from torch import nn
import cv2
import numpy as np
import argparse
from pathlib import Path
from tools.metric import Evaluator
from pytorch_lightning.loggers import CSVLogger
import random
import matplotlib.pyplot as plt
import json
from datetime import datetime
import matplotlib.pyplot as plt
import json
from datetime import datetime

# ===  ===
torch.backends.cudnn.benchmark = True  # cuDNN
torch.backends.cudnn.deterministic = False  #
# torch.set_float32_matmul_precision('medium')  # Tensor Core，

os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  #
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'  #

# torch.cuda.empty_cache()
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False  # False
    torch.backends.cudnn.benchmark = True  #

def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, help="Path to the config.", default='./configs/mss_mambanet.py')
    return parser.parse_args()

class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net
        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

        self.train_losses = []
        self.val_losses = []
        self.current_epoch_train_losses = []
        self.current_epoch_val_losses = []

        self.exp_dir = self._create_experiment_directory()

    def _create_experiment_directory(self):
        """"""
        model_name = self.config.weights_name if hasattr(self.config, 'weights_name') else 'unnamed_model'

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        exp_dir = Path(f"experiments/{model_name}_{timestamp}")
        exp_dir.mkdir(parents=True, exist_ok=True)

        (exp_dir / "loss_plots").mkdir(exist_ok=True)
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "logs").mkdir(exist_ok=True)

        print(f": {exp_dir}")
        return exp_dir

    def _plot_loss_curve(self, epoch):
        """"""
        if not self.train_losses:
            return

        plt.figure(figsize=(12, 8))
        epochs = list(range(1, len(self.train_losses) + 1))

        plt.plot(epochs, self.train_losses, 'b-', linewidth=2, label='Training Loss', marker='o', markersize=3)

        if self.val_losses and len(self.val_losses) >= len(epochs):
            plt.plot(epochs, self.val_losses[:len(epochs)], 'r-', linewidth=2, label='Validation Loss', marker='s', markersize=3)

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Training & Validation Loss Curve - {self.config.weights_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = self.exp_dir / "loss_plots" / f"loss_curve_epoch_{epoch:03d}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        loss_data = {
            'epochs': epochs,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses[:len(epochs)] if self.val_losses else [],
            'model_name': self.config.weights_name,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(self.exp_dir / "loss_plots" / "loss_data.json", 'w') as f:
            json.dump(loss_data, f, indent=2)

        print(f": {plot_path}")

    def forward(self, x):
        # only net is used in the prediction/inference
        seg_pre = self.net(x)
        return seg_pre

    def training_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']

        prediction = self.net(img)

        # ABCNet
        if isinstance(prediction, tuple):
            # ABCNet (main_output, aux_output16, aux_output32)
            if len(prediction) >= 3:
                loss = self.loss(prediction[0], mask) + 0.4 * self.loss(prediction[1], mask) + 0.4 * self.loss(prediction[2], mask)
            elif len(prediction) == 2:
                loss = self.loss(prediction[0], mask) + 0.4 * self.loss(prediction[1], mask)
            else:
                loss = self.loss(prediction[0], mask)
            pre_mask = nn.Softmax(dim=1)(prediction[0])
        else:
            loss = self.loss(prediction, mask)
            pre_mask = nn.Softmax(dim=1)(prediction)

        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        # batch
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.current_epoch_train_losses.append(loss.detach().cpu().item())

        return {"loss": loss}

    def on_train_epoch_end(self):
        # epoch
        if self.current_epoch_train_losses:
            epoch_avg_loss = np.mean(self.current_epoch_train_losses)
            self.train_losses.append(epoch_avg_loss)
            self.current_epoch_train_losses = []  # epoch

            print(f'Epoch {self.current_epoch} - : {epoch_avg_loss:.4f}')

        self._plot_loss_curve(self.current_epoch)

        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_train.F1())

        OA = np.nanmean(self.metrics_train.OA())
        iou_per_class = self.metrics_train.Intersection_over_Union()
        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('train:', eval_value)

        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)
        self.metrics_train.reset()
        log_dict = {'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']
        prediction = self.forward(img)
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask)

        self.log('val_loss', loss_val, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.current_epoch_val_losses.append(loss_val.detach().cpu().item())

        return {"loss_val": loss_val}

    def on_validation_epoch_end(self):
        # epoch
        if self.current_epoch_val_losses:
            epoch_avg_val_loss = np.mean(self.current_epoch_val_losses)
            self.val_losses.append(epoch_avg_val_loss)
            self.current_epoch_val_losses = []  # epoch

            print(f'Epoch {self.current_epoch} - : {epoch_avg_val_loss:.4f}')

        self._plot_loss_curve(self.current_epoch)

        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_val.F1())

        OA = np.nanmean(self.metrics_val.OA())
        iou_per_class = self.metrics_val.Intersection_over_Union()

        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('val:', eval_value)
        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)

        self.metrics_val.reset()
        log_dict = {'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.config.optimizer
        lr_scheduler = self.config.lr_scheduler

        return [optimizer], [lr_scheduler]

    def train_dataloader(self):

        return self.config.train_loader

    def val_dataloader(self):

        return self.config.val_loader

# training
def main():
    args = get_args()
    config = py2cfg(args.config_path)
    seed_everything(42)
    import torch
    # Tensor Core（！）
    torch.set_float32_matmul_precision('medium')  #  'high'
    checkpoint_callback = ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor,
                                          save_last=config.save_last, mode=config.monitor_mode,
                                          dirpath=config.weights_path,
                                          filename=config.weights_name)
    logger = CSVLogger('lightning_logs', name=config.log_name)

    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)

    trainer = pl.Trainer(
        devices=config.gpus,
        max_epochs=config.max_epoch,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        callbacks=[checkpoint_callback],
        strategy='auto',  # auto，PyTorch LightningGPU
        logger=logger,
        precision='32-true',  # ，
        accumulate_grad_batches=1,  #
        gradient_clip_val=1.0,  #
        enable_progress_bar=True,
        log_every_n_steps=50,  #
        val_check_interval=None,
        num_sanity_val_steps=0,  #
        deterministic=False,
        benchmark=True
    )
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)

if __name__ == "__main__":
   main()
