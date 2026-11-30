# 独立实验框架（AIP304 CW2）

用本机 conda 环境 `ads305` 单独跑分类实验，不复用主 notebook 的训练代码，但复用同一份**冻结数据**：
`artifacts/data_cleaning/clean_manifest.csv`（4,020 张，43 类）与 `class_mapping.csv`。

## 目录

```
experiments/
  common/          data.py / models.py / metrics.py / engine.py
  configs/         每个实验一个 JSON 配置
  train.py         训练入口（选模用验证集 Macro-F1，不碰测试集）
  evaluate.py      选模后单独评估测试集
  runs/            运行产物（自动生成）
```

## 运行（全部在 `D:\conda\envs\ads305\python.exe` 下）

```powershell
# 0) 冒烟测试：复现 M2，只跑 2 轮验证管线是否正常（约 2 分钟）
& "D:\conda\envs\ads305\python.exe" experiments/train.py --config experiments/configs/M2_repro.json --epochs 2

# 1) 正式复现 M2（应得到 val Macro-F1 ≈ 0.62，用于对齐）
& "D:\conda\envs\ads305\python.exe" experiments/train.py --config experiments/configs/M2_repro.json

# 2) 新实验（从性价比高到低，按需挑选）
& "D:\conda\envs\ads305\python.exe" experiments/train.py --config experiments/configs/M4_resnet50_randaug.json
& "D:\conda\envs\ads305\python.exe" experiments/train.py --config experiments/configs/M5_resnet50_randaug_mixup.json
& "D:\conda\envs\ads305\python.exe" experiments/train.py --config experiments/configs/M6_resnet50_384_randaug_mixup.json

# 3) 选模后评估测试集（在对应 run 目录上）
& "D:\conda\envs\ads305\python.exe" experiments/evaluate.py --run-dir experiments/runs/M5_resnet50_randaug_mixup
```

常用覆盖参数：`--epochs`、`--batch-size`、`--image-size`、`--num-workers`、`--device cpu`、`--name 新名字`。

## 每个实验改动点（相对原始 M2）

| 实验 | backbone | 分辨率 | 增强 | 正则 | 其它 |
|---|---|---|---|---|---|
| M2_repro | ResNet-18 | 224 | 仅水平翻转 | — | BN eval，对齐 notebook |
| M4_resnet50_randaug | ResNet-50 | 224 | RRC + RandAugment + RandomErasing | label smoothing 0.1 + cosine | — |
| M5_resnet50_randaug_mixup | ResNet-50 | 224 | 同上 | + MixUp 0.2 + CutMix 1.0 | — |
| M6_resnet50_384_randaug_mixup | ResNet-50 | 384 | 同上 | + MixUp/CutMix | AMP 控显存 |

## 关键实现说明

- **协议**：训练只用 train，选模只看 `val_macro_f1`，测试集在 `evaluate.py` 里才读取。
- **可复现**：seed=42、cudnn.deterministic、训练集打乱用固定 generator。
- **分类头**：自动按架构替换最后一层（resnet.fc / efficientnet.classifier[1] / convnext.classifier[2] / vit.heads.head）。
- **差分学习率**：head 用 `head_lr`，backbone 用 `backbone_lr`。
- **MixUp/CutMix**：在 batch 内实现，训练时用混合标签算 loss，进度监控仍用原始标签（近似）。
- **显存不足**：把 `--batch-size` 调小，或把配置里 `use_amp` 改为 `true`。

## 首次运行注意

- 会下载所选 backbone 的 ImageNet 预训练权重（需要联网，缓存于 `~/.cache/torch`）。
- 支持的 architecture：`resnet18/34/50/101`、`efficientnet_b0/b3`、`convnext_tiny/small`、`vit_b_16`
  （ViT 只支持 224，384 需自行加位置编码插值）。
