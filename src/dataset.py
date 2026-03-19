"""
dataset.py
----------
PyTorch Dataset cho FaceForensics++ và VietEKYC-Deepfake.

Cấu trúc thư mục mong đợi:
    data_dir/
    ├── train/real/*.jpg
    ├── train/fake/*.jpg
    ├── val/real/*.jpg
    ├── val/fake/*.jpg
    ├── test/real/*.jpg
    └── test/fake/*.jpg

Tác giả: Nguyễn Ngọc Thanh
"""

import os
import io
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ── Augmentation theo chuẩn ImageNet ─────────────────────────────────────────

def _jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Nén JPEG và đọc lại — giả lập artifact JPEG thực tế."""
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def get_train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.1, hue=0.05),
        transforms.Lambda(
            lambda img: _jpeg_compress(
                img, quality=int(np.random.choice([30, 50, 70, 90]))
            )
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_val_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ── Dataset ──────────────────────────────────────────────────────────────────

class DeepfakeDataset(Dataset):
    """
    Dataset đọc ảnh từ cấu trúc thư mục real/ và fake/.

    Args:
        data_dir: đường dẫn đến thư mục split (train/val/test)
        split: 'train' | 'val' | 'test'
        augment: có dùng augmentation không (chỉ train)
    """

    def __init__(self, data_dir: str, split: str = 'train',
                 augment: bool = True):
        self.samples = []
        self.labels  = []

        split_dir = os.path.join(data_dir, split)
        assert os.path.exists(split_dir), \
            f"Không tìm thấy thư mục: {split_dir}"

        for label, cls in enumerate(['real', 'fake']):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                print(f"Warning: không tìm thấy {cls_dir}, bỏ qua.")
                continue
            paths = glob.glob(os.path.join(cls_dir, '*.jpg')) + \
                    glob.glob(os.path.join(cls_dir, '*.png'))
            self.samples.extend(paths)
            self.labels.extend([label] * len(paths))

        assert len(self.samples) > 0, \
            f"Không tìm thấy ảnh nào trong {split_dir}"

        self.transform = (
            get_train_transform() if (augment and split == 'train')
            else get_val_transform()
        )

        print(f"[{split}] Real: {self.labels.count(0)} | "
              f"Fake: {self.labels.count(1)} | "
              f"Total: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img   = Image.open(self.samples[idx]).convert('RGB')
        label = self.labels[idx]
        return self.transform(img), label


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_dataloaders(data_dir: str,
                    batch_size: int = 32,
                    num_workers: int = 2):
    """
    Tạo train/val/test DataLoader.

    Returns:
        train_loader, val_loader, test_loader
    """
    train_ds = DeepfakeDataset(data_dir, 'train', augment=True)
    val_ds   = DeepfakeDataset(data_dir, 'val',   augment=False)
    test_ds  = DeepfakeDataset(data_dir, 'test',  augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    return train_loader, val_loader, test_loader