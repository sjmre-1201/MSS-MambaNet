import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
import re
import os
import random
from collections import defaultdict
from train_supervision import *
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import csv
import pandas as pd
from datetime import datetime

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from tools.cfg import py2cfg
from tools.metric import Evaluator

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

# ====================  ====================
def classify_period_by_filename(filename):
    """"""
    # （：165_0_0.png -> ['165', '0', '0']）
    numbers = re.findall(r'\d+', filename)

    if numbers:
        period_num = int(numbers[0])  #

        if period_num <= 200:
            return 'early'  #
        elif period_num <= 300:  # 165 + 290 = 455
            return 'mid'   #
        else:
            return 'late'  #

    filename_lower = filename.lower()

    if '' in filename_lower or 'pre' in filename_lower or 'early' in filename_lower:
        return 'early'
    elif '' in filename_lower or 'mid' in filename_lower or 'middle' in filename_lower:
        return 'mid'
    elif '' in filename_lower or 'post' in filename_lower or 'late' in filename_lower:
        return 'late'

    return 'unknown'

# ====================  ====================
def reconstruct_image_from_patches(patches_dict, patch_size=512, original_size=(1024, 1024)):
    """"""
    reconstructed_images = {}

    for base_name, patches_info in patches_dict.items():
        # ：24
        # ：0,1,2,3
        # ：4,5,6,7
        rows = 2  # 2
        cols = 4  # 4

        # ：2×512=1024，4×512=2048
        original_h = rows * patch_size  # 1024
        original_w = cols * patch_size  # 2048

        full_image = np.zeros((original_h, original_w), dtype=np.uint8)

        # patches
        patches_info.sort(key=lambda x: x['index'])

        for patch_info in patches_info:
            patch = patch_info['patch']
            patch_idx = patch_info['index']

            # patch（）
            #  =  *  +
            # ： =  // ， =  %
            row = patch_idx // cols  #  =  // （）
            col = patch_idx % cols   #  =  % （）

            start_h = row * patch_size
            start_w = col * patch_size

            end_h = min(start_h + patch_size, original_h)
            end_w = min(start_w + patch_size, original_w)

            # patch
            patch_h = end_h - start_h
            patch_w = end_w - start_w

            # patch
            full_image[start_h:end_h, start_w:end_w] = patch[:patch_h, :patch_w]

        reconstructed_images[base_name] = full_image

    return reconstructed_images

# ==================== RGB ====================
def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [0, 0, 0]  #
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255]  #
    return mask_rgb

def error_analysis_map(pred_mask, true_mask):
    """: =TP, =TN, =FP, =FN"""
    h, w = pred_mask.shape
    error_rgb = np.zeros((h, w, 3), dtype=np.uint8)

    tp = (pred_mask == 1) & (true_mask == 1)
    tn = (pred_mask == 0) & (true_mask == 0)
    fp = (pred_mask == 1) & (true_mask == 0)
    fn = (pred_mask == 0) & (true_mask == 1)

    error_rgb[tp] = [0, 0, 0]       # TP:
    error_rgb[tn] = [255, 255, 255]  # TN:
    error_rgb[fp] = [0, 0, 255]      # FP:  (BGR：B=0, G=0, R=255)
    error_rgb[fn] = [0, 255, 0]      # FN:  (BGR：B=0, G=255, R=0)

    return error_rgb

def img_writer(inp):
    (mask, mask_id, rgb, output_dir) = inp
    if rgb:
        mask_name_tif = os.path.join(output_dir, mask_id + '.png')
        mask_tif = label2rgb(mask)
        cv2.imwrite(mask_name_tif, mask_tif)
    else:
        mask_png = mask.astype(np.uint8)
        mask_name_png = os.path.join(output_dir, mask_id + '.png')
        cv2.imwrite(mask_name_png, mask_png)

def img_writer_raw(inp):
    """RGB（label2rgb）"""
    (img, img_id, output_dir) = inp
    filepath = os.path.join(output_dir, img_id + '.png')
    cv2.imwrite(filepath, img)

def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, required=True, help="Path to config")
    arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
    arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
    arg("--rgb", help="whether output rgb images", action='store_true')
    arg("--patch-size", type=int, default=512, help="Patch size used for splitting")
    arg("--original-size", type=int, nargs=2, default=[1024, 1024], help="Original image size (height width)")
    return parser.parse_args()

def generate_evaluation_table(period_evaluators, period_sample_counts, num_classes, output_path):
    """"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    period_results = {}

    for period in ['early', 'mid', 'late', 'overall']:
        evaluator = period_evaluators[period]

        iou_per_class = evaluator.Intersection_over_Union()
        f1_per_class = evaluator.F1()
        OA = evaluator.OA()

        mFA = np.nanmean(f1_per_class)
        mIoU = np.nanmean(iou_per_class)

        period_results[period] = {
            'OA': OA,
            'mFA': mFA,
            'mIoU': mIoU,
            'f1_per_class': f1_per_class,
            'iou_per_class': iou_per_class,
            'sample_count': period_sample_counts[period]
        }

    # ==================== CSV ====================
    csv_filename = output_path / f'evaluation_results_{timestamp}.csv'

    if num_classes == 2:
        class_names = ['Non-Building', 'Building']
    else:
        class_names = [f'Class_{i}' for i in range(num_classes)]

    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        headers = ['Period', 'Sample_Count'] + [f'{name}_F1' for name in class_names] + [f'{name}_IoU' for name in class_names] + ['OA', 'mFA', 'mIoU']
        writer.writerow(headers)

        periods_info = {
            'early': 'Early Period',
            'mid': 'Mid Period',
            'late': 'Late Period',
            'overall': 'Overall'
        }

        for period_key, period_name in periods_info.items():
            result = period_results[period_key]

            row = [period_name, result['sample_count']]

            # F1
            for f1_score in result['f1_per_class']:
                row.append(f"{f1_score:.4f}")

            # IoU
            for iou_score in result['iou_per_class']:
                row.append(f"{iou_score:.4f}")

            row.extend([
                f"{result['OA']:.4f}",
                f"{result['mFA']:.4f}",
                f"{result['mIoU']:.4f}"
            ])

            writer.writerow(row)

    print(f"CSV: {csv_filename}")

    # ==================== Markdown ====================
    md_filename = output_path / f'evaluation_results_{timestamp}.md'

    with open(md_filename, 'w', encoding='utf-8') as mdfile:
        mdfile.write("# \n\n")
        mdfile.write(f"****: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        mdfile.write("## \n\n")
        mdfile.write("|  |  | OA | mFA | mIoU |\n")
        mdfile.write("|------|--------|----|-----|------|\n")

        for period_key, period_name in periods_info.items():
            result = period_results[period_key]
            mdfile.write(f"| {period_name} | {result['sample_count']} | {result['OA']:.4f} | {result['mFA']:.4f} | {result['mIoU']:.4f} |\n")

        mdfile.write("\n")

        mdfile.write("## \n\n")

        for period_key, period_name in periods_info.items():
            if period_key == 'overall':
                continue

            result = period_results[period_key]

            mdfile.write(f"### {period_name} ({result['sample_count']} )\n\n")
            mdfile.write("|  | F1 | IoU |\n")
            mdfile.write("|------|--------|---------|\n")

            for i, (class_name, f1_score, iou_score) in enumerate(zip(class_names, result['f1_per_class'], result['iou_per_class'])):
                mdfile.write(f"| {class_name} | {f1_score:.4f} | {iou_score:.4f} |\n")

            mdfile.write("\n")

    print(f"Markdown: {md_filename}")

    # ====================  ====================
    summary_filename = output_path / f'evaluation_summary_{timestamp}.txt'

    with open(summary_filename, 'w', encoding='utf-8') as summary_file:
        summary_file.write("=" * 60 + "\n")
        summary_file.write("\n")
        summary_file.write("=" * 60 + "\n\n")

        summary_file.write(f": {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        summary_file.write(f": {period_results['overall']['sample_count']}\n\n")

        summary_file.write(":\n")
        summary_file.write("-" * 40 + "\n")
        for period_key, period_name in periods_info.items():
            if period_key == 'overall':
                continue
            summary_file.write(f"{period_name}: {period_results[period_key]['sample_count']} \n")

        summary_file.write("\n" + "=" * 60 + "\n")
        summary_file.write(":\n")
        summary_file.write("-" * 40 + "\n")

        overall = period_results['overall']
        summary_file.write(f" (OA): {overall['OA']:.4f}\n")
        summary_file.write(f"F1 (mFA): {overall['mFA']:.4f}\n")
        summary_file.write(f"IoU (mIoU): {overall['mIoU']:.4f}\n\n")

        summary_file.write("=" * 60 + "\n")
        summary_file.write(":\n")
        summary_file.write("-" * 40 + "\n")

        periods = ['early', 'mid', 'late']
        mIoU_scores = [period_results[p]['mIoU'] for p in periods]

        if mIoU_scores[2] > mIoU_scores[0]:
            summary_file.write("，。\n")
        elif mIoU_scores[2] < mIoU_scores[0]:
            summary_file.write("，。\n")
        else:
            summary_file.write("，。\n")

        summary_file.write(f"\n: {periods_info[periods[np.argmax(mIoU_scores)]]}\n")
        summary_file.write(f"mIoU: {max(mIoU_scores):.4f}\n")

    print(f": {summary_filename}")
    print(f"! : {output_path}")

def main():
    seed_everything(42)
    args = get_args()
    config = py2cfg(args.config_path)
    args.output_path.mkdir(exist_ok=True, parents=True)

    periods = ['early', 'mid', 'late']
    period_dirs = {}
    error_dirs = {}
    for period in periods:
        period_dir = args.output_path / period
        period_dir.mkdir(exist_ok=True, parents=True)
        period_dirs[period] = period_dir
        error_dir = period_dir / 'error_analysis'
        error_dir.mkdir(exist_ok=True, parents=True)
        error_dirs[period] = error_dir

    model = Supervision_Train.load_from_checkpoint(
        os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config, strict=False)

    print("=" * 60)
    print(":")
    print("=" * 60)

    model_dict = model.state_dict()
    pretrained_dict = torch.load(os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), map_location='cpu')['state_dict']

    missing_keys = []
    unexpected_keys = []

    for key in model_dict.keys():
        if key not in pretrained_dict:
            missing_keys.append(key)

    for key in pretrained_dict.keys():
        if key not in model_dict:
            unexpected_keys.append(key)

    print(f"missing_keys: {missing_keys}")
    print(f"unexpected_keys: {unexpected_keys}")

    print(":")
    print("-" * 40)

    # dstate
    layer_num = 1
    for name, module in model.named_modules():
        if 'VSSBlock' in str(type(module)):
            if hasattr(module, 'd_state'):
                print(f"layer: {layer_num:2d}  dstate: {module.d_state:2d}")
                layer_num += 1

    print("---final upsample expand_first---")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_m = total_params / 1e6
    print(f"Total trainable parameters: {total_params} ({total_params_m:.2f}M)")

    model.cuda()
    model.eval()

    period_evaluators = {
        'early': Evaluator(num_class=config.num_classes),
        'mid': Evaluator(num_class=config.num_classes),
        'late': Evaluator(num_class=config.num_classes),
        'overall': Evaluator(num_class=config.num_classes)
    }

    period_sample_counts = {
        'early': 0,
        'mid': 0,
        'late': 0,
        'overall': 0
    }

    for evaluator in period_evaluators.values():
        evaluator.reset()

    if args.tta == "lr":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[90]),
                tta.Scale(scales=[0.5, 0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)

    test_dataset = config.test_dataset

    # patch
    patches_by_base_image = defaultdict(list)
    true_patches_by_base_image = defaultdict(list)

    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=2,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )

        results = []
        error_results = []
        for input in tqdm(test_loader):
            # raw_prediction NxCxHxW
            raw_predictions = model(input['img'].cuda())

            image_ids = input["img_id"]
            masks_true = input['gt_semantic_seg']

            raw_predictions = nn.Softmax(dim=1)(raw_predictions)
            predictions = raw_predictions.argmax(dim=1)

            for i in range(raw_predictions.shape[0]):
                mask = predictions[i].cpu().numpy()
                true_mask = masks_true[i].cpu().numpy()
                image_id = image_ids[i]

                # ID
                period = classify_period_by_filename(image_id)

                period_evaluators[period].add_batch(pre_image=mask, gt_image=true_mask)
                period_evaluators['overall'].add_batch(pre_image=mask, gt_image=true_mask)

                period_sample_counts[period] += 1
                period_sample_counts['overall'] += 1

                # patch
                pattern_match = re.match(r'(\d+_\d+)_(\d+)\.', image_id)
                if pattern_match:
                    base_name = pattern_match.group(1)
                    patch_idx = int(pattern_match.group(2))

                    patches_by_base_image[base_name].append({
                        'patch': mask,
                        'index': patch_idx,
                        'period': period
                    })
                    true_patches_by_base_image[base_name].append({
                        'patch': true_mask,
                        'index': patch_idx,
                        'period': period
                    })
                else:
                    base_name_match = re.match(r'(.+)_\d+_\d+', image_id)
                    if base_name_match:
                        base_name = base_name_match.group(1)
                        patch_idx_match = re.search(r'_(\d+)_(\d+)', image_id)
                        if patch_idx_match:
                            patch_idx = int(patch_idx_match.group(2))
                            patches_by_base_image[base_name].append({
                                'patch': mask,
                                'index': patch_idx,
                                'period': period
                            })
                            true_patches_by_base_image[base_name].append({
                                'patch': true_mask,
                                'index': patch_idx,
                                'period': period
                            })

                mask_name = image_id
                results.append((mask, mask_name, args.rgb, args.output_path))

                error_map = error_analysis_map(mask, true_mask)
                error_results.append((error_map, mask_name + '_error', error_dirs[period]))

    # ====================  ====================
    print("" + "="*60)
    print("...")
    reconstructed_images = reconstruct_image_from_patches(
        patches_by_base_image,
        patch_size=args.patch_size,
        original_size=tuple(args.original_size)
    )

    reconstructed_true_images = reconstruct_image_from_patches(
        true_patches_by_base_image,
        patch_size=args.patch_size,
        original_size=tuple(args.original_size)
    )

    reconstructed_results = []
    reconstructed_error_results = []
    for base_name, full_mask in reconstructed_images.items():
        period = classify_period_by_filename(base_name)
        output_dir = period_dirs[period]
        reconstructed_results.append((full_mask, base_name + '_reconstructed', args.rgb, output_dir))

        if base_name in reconstructed_true_images:
            full_true_mask = reconstructed_true_images[base_name]
            full_error_map = error_analysis_map(full_mask, full_true_mask)
            reconstructed_error_results.append((full_error_map, base_name + '_reconstructed_error', error_dirs[period]))

    # ====================  ====================
    print("" + "="*60)
    print(":")
    print("="*60)

    for period in ['early', 'mid', 'late', 'overall']:
        evaluator = period_evaluators[period]

        iou_per_class = evaluator.Intersection_over_Union()
        f1_per_class = evaluator.F1()
        OA = evaluator.OA()

        # （mFAmIoU）
        mFA = np.nanmean(f1_per_class)
        mIoU = np.nanmean(iou_per_class)

        period_name = {'early': '', 'mid': '', 'late': '', 'overall': ''}[period]
        print(f"{period_name} (: {period_sample_counts[period]})")
        print("-" * 40)

        if config.num_classes == 2:
            class_names = ['', '']
        else:
            class_names = [f'{i}' for i in range(config.num_classes)]

        for class_name, class_iou, class_f1 in zip(class_names, iou_per_class, f1_per_class):
            print(f'{class_name}: F1={class_f1:.4f}, IoU={class_iou:.4f}')

        print(f" (OA): {OA:.4f}")
        print(f"F1 (mFA): {mFA:.4f}")
        print(f"IoU (mIoU): {mIoU:.4f}")

    # ====================  ====================
    print("" + "="*60)
    print("...")

    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)

    mpp.Pool(processes=mp.cpu_count()).map(img_writer_raw, error_results)

    mpp.Pool(processes=mp.cpu_count()).map(img_writer, reconstructed_results)

    mpp.Pool(processes=mp.cpu_count()).map(img_writer_raw, reconstructed_error_results)
    t1 = time.time()

    img_write_time = t1 - t0
    print(f'，: {img_write_time:.2f} ')

    print(f":")
    print(f": {len(reconstructed_images)}")
    for period in ['early', 'mid', 'late']:
        period_name = {'early': '', 'mid': '', 'late': ''}[period]
        count = sum(1 for img_info in reconstructed_results if period in img_info[1])
        print(f"{period_name}: {count}")

    # ====================  ====================
    print("" + "="*60)
    print("...")

    generate_evaluation_table(
        period_evaluators,
        period_sample_counts,
        config.num_classes,
        args.output_path
    )

if __name__ == "__main__":
    main()