import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import matplotlib.pyplot as plt
import albumentations as albu
import os
import matplotlib.patches as mpatches
from PIL import Image
import random
from .transform import *

# Classes and palette
CLASSES = ('Non-Building', 'Building')
PALETTE = [[255, 255, 255], [0, 0, 0]]  # white=background, black=building



ORIGIN_IMG_SIZE = (512, 512)
INPUT_IMG_SIZE = (512, 512)
TEST_IMG_SIZE = (512, 512)

def get_period_from_filename(img_id):
    """Map image ID prefix to disaster phase: 160-199=early(0), 259-295=mid(1), 420-429=late(2)."""
    try:
        prefix = int(img_id.split('_')[0])
        if 160 <= prefix <= 199:
            return 0  # early phase
        elif 259 <= prefix <= 295:
            return 1  # mid phase
        elif 420 <= prefix <= 429:
            return 2  # late phase
        else:
            return 1  # default: mid
    except:
        return 1  # default: mid

def get_training_transform():
    train_transform = [
        albu.RandomRotate90(p=0.5),
        albu.Normalize()
    ]
    return albu.Compose(train_transform, additional_targets={'mask': 'mask'})

def get_val_transform():
    val_transform = [
        albu.Normalize()
    ]
    return albu.Compose(val_transform, additional_targets={'mask': 'mask'})

train_aug = get_training_transform()
val_aug = get_val_transform()


class DisasterBuildingDynamicDataset(Dataset):
    def __init__(self, data_root=r'data/disaster_building/test', mode='val',
                 img_dir='images_1024', mask_dir='masks_1024',
                 img_suffix='.png', mask_suffix='.png', transform=val_aug, mosaic_ratio=0.0,
                 img_size=ORIGIN_IMG_SIZE):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size
        self.img_ids = self.get_img_ids(self.data_root, self.img_dir, self.mask_dir)
        
        # precompute phase for all samples
        self.periods = [get_period_from_filename(img_id) for img_id in self.img_ids]
        


    def __getitem__(self, index):
        p_ratio = random.random()
        if p_ratio > self.mosaic_ratio or self.mode == 'val' or self.mode == 'test':
            img, mask = self.load_img_and_mask(index)
            # ensure consistent image and mask size
            if img.size != mask.size:
                width, height = img.size
                mask = mask.resize((int(width), int(height)), Image.NEAREST)
            if self.transform:
                # convert to numpy array
                img_array = np.array(img)
                mask_array = np.array(mask)
                transformed = self.transform(image=img_array, mask=mask_array)
                img = transformed['image']
                mask = transformed['mask']
        else:
            img, mask = self.load_mosaic_img_and_mask(index)
            # ensure consistent image and mask size
            if img.size != mask.size:
                width, height = img.size
                mask = mask.resize((int(width), int(height)), Image.NEAREST)
            if self.transform:
                # convert to numpy array
                img_array = np.array(img)
                mask_array = np.array(mask)
                transformed = self.transform(image=img_array, mask=mask_array)
                img = transformed['image']
                mask = transformed['mask']

        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
        mask = torch.from_numpy(np.array(mask)).long()
        img_id = self.img_ids[index]
        phase = self.periods[index]
        
        results = dict(
            img_id=img_id, 
            img=img, 
            gt_semantic_seg=mask,
            phase=torch.tensor(phase, dtype=torch.long)  # add phase information
        )
        return results

    def __len__(self):
        return len(self.img_ids)

    def get_img_ids(self, data_root, img_dir, mask_dir):
        img_filename_list = os.listdir(osp.join(data_root, img_dir))
        mask_filename_list = os.listdir(osp.join(data_root, mask_dir))
        assert len(img_filename_list) == len(mask_filename_list)
        img_ids = [str(id.split('.')[0]) for id in mask_filename_list]
        return img_ids

    def load_img_and_mask(self, index):
        img_id = self.img_ids[index]
        img_path = osp.join(self.data_root, self.img_dir, img_id + self.img_suffix)
        mask_path = osp.join(self.data_root, self.mask_dir, img_id + self.mask_suffix)
        
        # optimized image loading
        try:
            img = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # return empty image as fallback
            img = Image.new('RGB', self.img_size, (0, 0, 0))
            mask = Image.new('L', self.img_size, 0)
            return img, mask
        
        # resize image
        img = img.resize(self.img_size, Image.BICUBIC)  # faster interpolation
        mask = mask.resize(self.img_size, Image.NEAREST)
        
        return img, mask

    def load_mosaic_img_and_mask(self, index):
        # simplified mosaic augmentation
        return self.load_img_and_mask(index)

# dataset instances
train_dataset_root = r'data/disaster_building/train'
val_dataset_root = r'data/disaster_building/test'

# training dataset
disaster_building_train_dynamic_dataset = DisasterBuildingDynamicDataset(
    data_root=train_dataset_root,
    mode='train',
    mosaic_ratio=0.25,
    transform=train_aug
)

# validation dataset
disaster_building_val_dynamic_dataset = DisasterBuildingDynamicDataset(
    data_root=val_dataset_root,
    mode='val',
    transform=val_aug
)

# test dataset
disaster_building_test_dynamic_dataset = DisasterBuildingDynamicDataset(
    data_root=val_dataset_root,
    mode='test',
    transform=val_aug
)