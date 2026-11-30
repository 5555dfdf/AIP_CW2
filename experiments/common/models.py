"""模型构建：torchvision 预训练 backbone + 替换分类头。"""

import torch.nn as nn
import torchvision.models as models

# architecture -> (builder, weights enum)
_ARCH = {
    "resnet18": (models.resnet18, models.ResNet18_Weights),
    "resnet34": (models.resnet34, models.ResNet34_Weights),
    "resnet50": (models.resnet50, models.ResNet50_Weights),
    "resnet101": (models.resnet101, models.ResNet101_Weights),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights),
    "convnext_small": (models.convnext_small, models.ConvNeXt_Small_Weights),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights),
}

# 各架构「分类头」参数名前缀，用于区分 head / backbone 的学习率。
_HEAD_PREFIX = {
    "resnet": "fc.",
    "efficientnet": "classifier.",
    "convnext": "classifier.",
    "vit": "heads.",
}


def head_prefix(architecture):
    for key, prefix in _HEAD_PREFIX.items():
        if architecture.startswith(key):
            return prefix
    raise ValueError(f"未识别的 architecture 头部前缀：{architecture}")


def _replace_head(model, architecture, num_classes):
    if architecture.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif architecture.startswith("convnext"):
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    elif architecture.startswith("vit"):
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"不支持的 architecture：{architecture}")


def get_weights(architecture, weights_tag):
    """按名字取预训练权重枚举（DEFAULT / IMAGENET1K_V1 等）。"""
    _, weights_enum = _ARCH[architecture]
    if weights_tag in (None, "", "DEFAULT"):
        return weights_enum.DEFAULT
    return getattr(weights_enum, weights_tag)


def build_model(architecture, weights_tag, num_classes, pretrained=True):
    """构建模型；pretrained=False 时用随机权重（用于加载 checkpoint）。"""
    if architecture not in _ARCH:
        raise ValueError(f"不支持的 architecture：{architecture}，可选：{list(_ARCH)}")

    builder, _ = _ARCH[architecture]
    weights = None
    if pretrained:
        weights = get_weights(architecture, weights_tag)
        model = builder(weights=weights)
    else:
        model = builder(weights=None)

    _replace_head(model, architecture, num_classes)
    return model, weights
