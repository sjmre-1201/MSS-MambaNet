import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DynamicPhaseAwareLoss(nn.Module):
    """


    ：
    1.
    2.
    3.
    """

    def __init__(self,
                 phase_weights=None,           #
                 alpha=0.25,
                 gamma=2.0,
                 dice_weight=1.0,
                 focal_weight=1.0,
                 ignore_index=254,
                 num_classes=2,
                 building_label=1,              # ：1
                 dynamic_strategy='sqrt'):      #
        super().__init__()

        self.phase_weights = phase_weights or {
            0: 0.8,  # ：，
            1: 1.5,  # ：，
            2: 2.5   # ：，
        }
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.building_label = building_label
        self.dynamic_strategy = dynamic_strategy

        self.loss_stats = {
            'total_loss': [],
            'focal_loss': [],
            'dice_loss': [],
            'dynamic_weights': {0: [], 1: [], 2: []}
        }

    def calculate_dynamic_weight(self, targets, phase):
        """
        ： +
        """
        batch_size = targets.shape[0]
        dynamic_weights = torch.ones(batch_size, device=targets.device, dtype=torch.float32)

        #  phase  None
        if phase is None:
            #  phase ，
            phase = [1.0] * batch_size  # 1.0

        for b in range(batch_size):
            building_pixels = (targets[b] == self.building_label).sum().float()
            background_pixels = (targets[b] == 0).sum().float()
            total_pixels = building_pixels + background_pixels

            building_ratio = building_pixels / total_pixels if total_pixels > 0 else 0

            if building_pixels > 0:
                imbalance_ratio = background_pixels / building_pixels
            else:
                imbalance_ratio = float('inf')

            if self.dynamic_strategy == 'sqrt':
                base_weight = torch.sqrt(imbalance_ratio) if imbalance_ratio != float('inf') else 10.0
            elif self.dynamic_strategy == 'linear':
                base_weight = imbalance_ratio if imbalance_ratio != float('inf') else 10.0
            elif self.dynamic_strategy == 'log':
                base_weight = torch.log(imbalance_ratio + 1) if imbalance_ratio != float('inf') else 10.0
            else:  # adaptive
                if building_ratio > 0.6:      #
                    base_weight = 0.5
                elif building_ratio > 0.4:    #
                    base_weight = 1.0
                elif building_ratio > 0.2:    #
                    base_weight = 2.0
                else:                        #
                    base_weight = 5.0

            phase_idx = phase[b].item() if torch.is_tensor(phase[b]) else phase[b]
            phase_weight = self.phase_weights.get(phase_idx, 1.0)

            # ： ×
            final_weight = base_weight * phase_weight

            final_weight = max(0.1, min(10.0, final_weight))

            dynamic_weights[b] = final_weight

            phase_idx_int = int(phase_idx)
            self.loss_stats['dynamic_weights'][phase_idx_int].append(final_weight)

        return dynamic_weights

    def phase_aware_focal_loss(self, inputs, targets, phase_weights):
        """Focal Loss（）"""
        targets_mapped = targets.clone()
        targets_mapped[targets == self.building_label] = 1  # 255 -> 1 ()
        targets_mapped[targets == 0] = 0                     # 0 -> 0 ()

        # ignore_index
        targets_mapped[targets == self.ignore_index] = -100  #

        # One-hot
        targets_one_hot = F.one_hot(targets_mapped, self.num_classes).permute(0, 3, 1, 2).float()

        # Focal Loss
        log_prob = F.log_softmax(inputs, dim=1)
        ce_loss = -targets_one_hot * log_prob
        ce_loss = ce_loss.sum(dim=1)

        prob = torch.exp(log_prob)
        pt = (targets_one_hot * prob).sum(dim=1)
        focal_weight = (1 - pt) ** self.gamma

        alpha_weight = targets_one_hot * self.alpha + (1 - targets_one_hot) * (1 - self.alpha)
        alpha_weight = alpha_weight.sum(dim=1)

        focal_loss = alpha_weight * focal_weight * ce_loss

        weight_map = torch.ones_like(targets_mapped, dtype=torch.float32)
        for b in range(targets.shape[0]):
            building_mask = (targets_mapped[b] == 1)  #
            weight_map[b][building_mask] = phase_weights[b]

        weighted_focal_loss = focal_loss * weight_map

        # ignore_index (target)
        valid_mask = (targets_mapped >= 0)  #
        if valid_mask.sum() > 0:
            return weighted_focal_loss[valid_mask].mean()
        return torch.tensor(0.0, device=inputs.device)

    def phase_aware_dice_loss(self, inputs, targets, phase_weights):
        """Dice Loss（）"""
        batch_size, num_classes = inputs.shape[0], self.num_classes

        inputs = F.softmax(inputs, dim=1)
        inputs_flat = inputs.view(batch_size, num_classes, -1)

        targets_flat = targets.clone()
        targets_flat[targets_flat == self.building_label] = 1  # 255 -> 1 ()
        targets_flat[targets_flat == 0] = 0                     # 0 -> 0 ()

        # ignore_index
        ignore_mask = (targets == self.ignore_index)
        targets_flat[ignore_mask] = -1  #

        valid_mask = targets_flat >= 0

        # targets_flat
        targets_flat = targets_flat.long()
        targets_flat[targets_flat < 0] = 0  # ，one_hot

        targets_flat = F.one_hot(targets_flat, num_classes).permute(0, 3, 1, 2)
        targets_flat = targets_flat.contiguous().view(batch_size, num_classes, -1)

        # Dice
        intersection = (inputs_flat * targets_flat).sum(-1)
        union = inputs_flat.sum(-1) + targets_flat.sum(-1)
        dice = (2. * intersection + 1.0) / (union + 1.0)
        dice_loss = 1 - dice

        class_weights = torch.ones_like(dice_loss)
        for b in range(batch_size):
            class_weights[b, 1] = phase_weights[b]  #

        weighted_dice_loss = dice_loss * class_weights

        return weighted_dice_loss.mean()

    def forward(self, predictions, targets, phases):
        """："""
        if isinstance(predictions, (list, tuple)):
            main_pred = predictions[0]
            aux_preds = predictions[1:]
        else:
            main_pred = predictions
            aux_preds = []

        # 🔥 ：
        dynamic_weights = self.calculate_dynamic_weight(targets, phases)

        focal_loss = self.phase_aware_focal_loss(main_pred, targets, dynamic_weights)
        dice_loss = self.phase_aware_dice_loss(main_pred, targets, dynamic_weights)

        total_loss = self.focal_weight * focal_loss + self.dice_weight * dice_loss

        if aux_preds:
            aux_loss = 0.0
            for aux_pred in aux_preds:
                aux_focal = self.phase_aware_focal_loss(aux_pred, targets, dynamic_weights)
                aux_dice = self.phase_aware_dice_loss(aux_pred, targets, dynamic_weights)
                aux_loss += (aux_focal + aux_dice)
            total_loss += 0.4 * aux_loss / len(aux_preds)

        self.loss_stats['total_loss'].append(total_loss.item())
        self.loss_stats['focal_loss'].append(focal_loss.item())
        self.loss_stats['dice_loss'].append(dice_loss.item())

        return total_loss

    def get_loss_stats(self):
        """"""
        stats = {
            'avg_total_loss': 0.0,
            'avg_focal_loss': 0.0,
            'avg_dice_loss': 0.0
        }

        if self.loss_stats['total_loss']:
            stats['avg_total_loss'] = np.mean(self.loss_stats['total_loss'])
            stats['avg_focal_loss'] = np.mean(self.loss_stats['focal_loss'])
            stats['avg_dice_loss'] = np.mean(self.loss_stats['dice_loss'])

        phase_names = ['', '', '']
        for phase in [0, 1, 2]:
            weights_list = self.loss_stats['dynamic_weights'][phase]
            if weights_list:
                # CUDACPUnumpy
                weights_cpu = [w.cpu() if w.is_cuda else w for w in weights_list]
                avg_weight = np.mean(weights_cpu)
                std_weight = np.std(weights_cpu)
                phase_name = phase_names[phase]
                stats[f'{phase_name}_'] = avg_weight
                stats[f'{phase_name}_'] = std_weight

        return stats

    def reset_stats(self):
        """"""
        self.loss_stats = {
            'total_loss': [],
            'focal_loss': [],
            'dice_loss': [],
            'dynamic_weights': {0: [], 1: [], 2: []}
        }

def test_dynamic_weights():
    """"""
    print("🚀 ")
    print("=" * 60)

    test_scenarios = [
        {"building_ratio": 0.1, "phase": 0, "name": "-"},
        {"building_ratio": 0.4, "phase": 1, "name": "-"},
        {"building_ratio": 0.7, "phase": 2, "name": "-"}
    ]

    criterion = DynamicPhaseAwareLoss(
        phase_factors={0: 2.0, 1: 1.5, 2: 1.0},
        building_label=255,
        dynamic_strategy='sqrt'
    )

    print(":")
    for scenario in test_scenarios:
        batch_size, h, w = 1, 100, 100
        pred = torch.randn(batch_size, 2, h, w)
        targets = torch.zeros(batch_size, h, w, dtype=torch.long)

        building_count = int(h * w * scenario["building_ratio"])
        targets.flat[:building_count] = 255  #

        phases = torch.tensor([scenario["phase"]])

        loss = criterion(pred, targets, phases)

        stats = criterion.get_loss_stats()
        phase_name = ['', '', ''][scenario["phase"]]
        avg_weight = stats.get(f'{phase_name}_', 0)

        print(f"{scenario['name']}:")
        print(f"  : {scenario['building_ratio']:.2f}")
        print(f"  : {criterion.phase_factors[scenario['phase']]:.1f}")
        print(f"  : {avg_weight:.3f}")
        print()

