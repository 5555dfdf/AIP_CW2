"""数据加载：读取冻结清单、构建 transform / Dataset / DataLoader / 类别权重。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ResizePad:
    """保持宽高比缩放后填充到正方形，不裁切图像边缘（与主 notebook 一致）。"""

    def __init__(self, size, color=(124, 116, 104)):
        self.size = size
        self.color = color

    def __call__(self, image):
        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=Image.Resampling.BILINEAR,
            color=self.color,
        )


class PlantDiseaseDataset(Dataset):
    def __init__(self, frame, data_dir, transform=None):
        self.frame = frame.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = self.data_dir / row["relative_path"]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["class_id"])


def load_manifest(root):
    """读取并校验冻结的清洗产物，返回数据框、类别信息与数据目录。"""
    root = Path(root)
    out_dir = root / "artifacts" / "data_cleaning"

    checksums = json.loads(
        (out_dir / "checksums.json").read_text(encoding="utf-8")
    )
    for name in ("clean_manifest.csv", "class_mapping.csv"):
        actual = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        if actual != checksums[name]:
            raise RuntimeError(f"{name} 校验失败，请检查清洗产物。")

    clean_df = pd.read_csv(out_dir / "clean_manifest.csv", encoding="utf-8-sig")
    if "included" in clean_df.columns:
        clean_df = clean_df[clean_df["included"].astype(bool)]

    class_df = (
        pd.read_csv(out_dir / "class_mapping.csv", encoding="utf-8-sig")
        .sort_values("class_id")
        .reset_index(drop=True)
    )
    num_classes = len(class_df)
    class_ids = class_df["class_id"].tolist()
    assert class_ids == list(range(num_classes))
    class_names = class_df["Disease"].tolist()

    data_dir = root / "plantseg"
    return clean_df, class_df, class_names, num_classes, data_dir, checksums


def build_transforms(config, mean, std):
    """按 config 构建训练/评估 transform。

    训练 resize 支持两种模式：
      - "pad"：ResizePad（与原始 M2 一致）
      - "random_crop"：RandomResizedCrop（更强，推荐用于新实验）
    增强项通过 config["augmentation"] 开启。
    """
    size = int(config["image_size"])
    pad_rgb = tuple(round(float(m) * 255) for m in mean)

    aug = config.get("augmentation", {}) or {}
    randaug_num_ops = int(aug.get("randaugment_num_ops", 0) or 0)
    randaug_magnitude = int(aug.get("randaugment_magnitude", 9) or 9)
    trivial = bool(aug.get("trivialaugment", False))
    color_jitter = aug.get("color_jitter", None)
    erasing_p = float(aug.get("random_erasing_p", 0.0) or 0.0)
    hflip_p = float(aug.get("horizontal_flip", 0.5) if aug.get("horizontal_flip") is not None else 0.5)

    mode = config.get("train_resize_mode", "pad")
    if mode == "random_crop":
        scale = tuple(config.get("random_crop_scale", [0.5, 1.0]))
        ops = [transforms.RandomResizedCrop(size, scale=scale)]
    else:
        ops = [ResizePad(size, color=pad_rgb)]

    if hflip_p > 0:
        ops.append(transforms.RandomHorizontalFlip(p=hflip_p))
    if trivial:
        ops.append(transforms.TrivialAugmentWide())
    elif randaug_num_ops > 0:
        ops.append(
            transforms.RandAugment(
                num_ops=randaug_num_ops, magnitude=randaug_magnitude
            )
        )
    if color_jitter:
        ops.append(transforms.ColorJitter(**color_jitter))

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))
    if erasing_p > 0:
        ops.append(transforms.RandomErasing(p=erasing_p))

    train_transform = transforms.Compose(ops)
    eval_transform = transforms.Compose(
        [
            ResizePad(size, color=pad_rgb),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def build_loaders(config, clean_df, data_dir, train_transform, eval_transform, seed):
    batch_size = int(config["batch_size"])
    num_workers = int(config.get("num_workers", 0) or 0)
    pin_memory = torch.cuda.is_available()

    frames = {
        split: clean_df[clean_df["split"].eq(split)].reset_index(drop=True)
        for split in ("train", "val", "test")
    }
    datasets = {
        "train": PlantDiseaseDataset(frames["train"], data_dir, train_transform),
        "val": PlantDiseaseDataset(frames["val"], data_dir, eval_transform),
        "test": PlantDiseaseDataset(frames["test"], data_dir, eval_transform),
    }

    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split, dataset in datasets.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator if split == "train" else None,
        )
    return loaders, frames


def build_class_weights(train_frame, num_classes, rule):
    """构造类别损失权重。

    rule:
      - "none"：无权重
      - "inverse"：1/count，归一化到均值 1
      - "inverse_sqrt"：1/sqrt(count)，归一化到均值 1（对应 M3 规则）
    """
    if not rule or rule == "none":
        return None
    counts = train_frame["class_id"].value_counts()
    counts = np.array(
        [counts.get(c, 1) for c in range(num_classes)], dtype=float
    )
    if rule == "inverse":
        weights = 1.0 / counts
    elif rule == "inverse_sqrt":
        weights = 1.0 / np.sqrt(counts)
    else:
        raise ValueError(f"未知 class_weight_rule：{rule}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)
