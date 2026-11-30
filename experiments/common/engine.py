"""训练/评估引擎：epoch 循环、MixUp/CutMix、学习率调度、Focal loss。"""

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = (1.0 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _mixup(x, y, alpha, device):
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0), device=device)
    mixed = lam * x + (1.0 - lam) * x[index]
    return mixed, y, y[index], lam


def _cutmix(x, y, alpha, device):
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0), device=device)
    _, _, height, width = x.shape
    cx = int(np.random.uniform(0, width))
    cy = int(np.random.uniform(0, height))
    cut_w = int(width * math.sqrt(1.0 - lam))
    cut_h = int(height * math.sqrt(1.0 - lam))
    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + cut_w // 2, width)
    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + cut_h // 2, height)
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (width * height)
    return mixed, y, y[index], lam


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    mixup_alpha=0.0,
    cutmix_alpha=0.0,
    mix_prob=0.5,
    bn_mode="train",
    use_amp=False,
):
    model.train()
    if bn_mode == "eval":
        # 沿用主 notebook 的做法：训练时 BN 保持 eval，用预训练均值/方差。
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()

    total_loss = 0.0
    n = 0
    y_true, y_pred = [], []

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        do_mixup = mixup_alpha > 0
        do_cutmix = cutmix_alpha > 0
        mixed = False
        if do_mixup and do_cutmix:
            if np.random.rand() < mix_prob:
                images, y_a, y_b, lam = _cutmix(images, labels, cutmix_alpha, device)
            else:
                images, y_a, y_b, lam = _mixup(images, labels, mixup_alpha, device)
            mixed = True
        elif do_mixup:
            images, y_a, y_b, lam = _mixup(images, labels, mixup_alpha, device)
            mixed = True
        elif do_cutmix:
            images, y_a, y_b, lam = _cutmix(images, labels, cutmix_alpha, device)
            mixed = True

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            if mixed:
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)

        # 混合增强时用原始标签做进度监控（近似）。
        with torch.no_grad():
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

    return total_loss / n, y_true, y_pred


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss = 0.0
    n = 0
    y_true, y_pred, probs = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        probs.append(torch.softmax(logits.float(), dim=1).cpu())

    probs = torch.cat(probs, dim=0).numpy()
    return total_loss / n, y_true, y_pred, probs


def build_scheduler(optimizer, config):
    name = config.get("scheduler", "none")
    epochs = int(config["epochs"])
    warmup = int(config.get("warmup_epochs", 0) or 0)

    if name == "cosine":
        if warmup > 0:

            def lr_lambda(epoch):
                if epoch < warmup:
                    return (epoch + 1) / warmup
                progress = (epoch - warmup) / max(1, epochs - warmup)
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if name in (None, "none"):
        return None
    raise ValueError(f"未知 scheduler：{name}")
