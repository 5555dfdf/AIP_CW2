# AIP304 Coursework 2 · PlantSeg 图片分类（Option 1）

用单张 RGB 图像识别 43 个「植物 + 病害」类别。标准闭集分类任务：测试图未见过，但其类别在训练中已出现。

三个交付物：

1. **`AIP_CW2.ipynb`** —— 主 notebook（可自包含运行，见下）
2. **`report/AIP304_CW2_Report.pdf`** —— 不超过 5 页的报告
3. **视频** —— 不超过 3 分钟，每位组员出镜

## 运行 notebook（Colab / Kaggle）

notebook 是自包含的：在 Google Colab 或 Kaggle 中打开 `AIP_CW2.ipynb`，从上到下 **Run all** 即可，无需手动准备数据。首次运行会自动：

1. 从 Zenodo 下载 `plantseg.zip`（约 1.06 GB）并校验 SHA-256；
2. 解压出所需的 `images/` 与 `Metadata.csv`（再次校验）；
3. 依次完成数据清洗、类别分布探索、M0–M3 训练与最终评估。

说明：

- 建议选 **GPU**；完整训练 M1/M2/M3 各 20 轮，RTX 4050 Laptop 约 47 分钟，云端视硬件而定。只做权重推理用 CPU 也可（慢一些）。
- Kaggle 需在设置中开启 **Internet**。
- 仓库不分发原始图片（`plantseg/` 与 `*.zip` 均在 `.gitignore`）；数据由 notebook 从 Zenodo 下载并校验。

### 快速演示（不重训，约 10–20 分钟）

只想复现仓库里已提交的权重、不重训模型时，按顺序只运行 **第 1.5 节 → 第 2–12 节 → 第 22–24 节**（跳过第 13–21 节的完整训练）：

- 第 1.5 节下载并校验数据；第 2–8 节完成清洗、生成清单；第 9–12 节画类别分布/训练样本图并跑 M0 基线；
- 第 22–24 节读取已提交的三个正式权重 `artifacts/baseline/M1_frozen|M2_finetune|M3_weighted/best_model.pt`，按验证 Macro-F1 选模、跑测试、生成混淆矩阵与预测图集。

选模代码会自动读取各模型目录下最新的**跑满 20 轮**的训练目录（例如 `M1_frozen_02`）；只有未跑满 `history.csv` 的目录会被跳过，避免误用半成品。

## 结果

| 实验 | 验证 Macro-F1 | 测试 Macro-F1 | 测试准确率 | 测试平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| M0：多数类 | 0.0032 | 0.0034 | 8.00% | 2.33% |
| M1：只训练最后一层 | 0.6272 | 0.5598 | 60.38% | 55.08% |
| M2：微调 ResNet-18 | 0.6218 | 0.6091 | 65.00% | 60.44% |
| M3：微调 + 类别加权 | 0.6423 | 0.5943 | 65.50% | 60.93% |

按验证 Macro-F1 选定 M3（第 6 轮）；M2 在最终测试上的 Macro-F1 更高。完整数据见 `artifacts/final_evaluation/test_comparison.csv`、`top_test_confusions.csv` 与 `report_results_notes.md`。

## 后续实验：更强模型与增强（`experiments/`，尚未并入主 notebook）

> 新发现，待后续合并进 `AIP_CW2.ipynb` 与 `report/`。

在本地 conda 环境 `ads305` 下用独立脚本 `experiments/` 做了进一步探索，复用同一份冻结数据与「验证 Macro-F1 选模、锁定后才读测试集」的协议。相对原方案的主要改动：ResNet-50 替代 ResNet-18、RandAugment + RandomResizedCrop + RandomErasing 强增强、MixUp/CutMix、label smoothing、cosine 调度、以及 224→384 分辨率。

| 实验 | 验证 Macro-F1 | 测试 Macro-F1 | 测试准确率 | 测试平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| M4：ResNet-50 @224（强增强，无 mixup） | 0.7704 | 0.7246 | 76.12% | 71.74% |
| M5：ResNet-50 @224（+ MixUp/CutMix） | 0.7599 | 0.7359 | 78.12% | 73.21% |
| M6：ResNet-50 @384（+ MixUp/CutMix） | **0.8067** | **0.7919** | **82.50%** | **78.17%** |
| M5+M6 集成（平均 softmax） | 0.7894 | 0.7930 | 82.75% | 78.43% |

**结论**：相对原 M2（测试 Macro-F1 0.6091），M6 提升 **+18.3 个百分点**、准确率 65.00%→82.50%，且验证→测试衰减仅约 1.5 个点。贡献分解：换 ResNet-50 + 强增强（M2→M4，+11.6）、MixUp/CutMix（M4→M5，+1.1，主要改善泛化）、384 分辨率（M5→M6，+5.6）；集成因成员模型高度相似增益极小（+0.1）。完整结果与复现命令见 `experiments/README.md` 与 `experiments/results_summary.csv`。

## 数据与实验协议

- **数据**：PlantSeg v7（DOI `10.5281/zenodo.17719108`）。下载地址、归档大小与 SHA-256 记录在 `artifacts/data_cleaning/release_verification.json`。
- **子集**：保留九个宿主（apple、banana、citrus、corn、potato、soybean、tomato、wheat、zucchini）→ 43 类，保留官方 70/10/20 划分。
- **清洗**：对每张图计算文件字节与解码后 RGB 像素两种 SHA-256，用并查集合并「文件相同或 RGB 相同」的记录，整组排除所有重复组成员。4,349 张候选图排除 329 张后保留 4,020 张（训练 2,780 / 验证 440 / 测试 800），各覆盖全部 43 类。
- **防泄漏与一致性**：所有模型共用冻结后的 `clean_manifest.csv` 与 `class_mapping.csv`；只用 RGB 图像，不把含类别的文件名/元数据当输入；用验证 Macro-F1 选模与选轮，锁定配置后才读测试集。
- **局限**：近重复尚未核查，已作为局限记录。

## 仓库结构

```
AIP_CW2.ipynb            主 notebook（数据获取 → 清洗 → 探索 → 训练 → 评估）
report/                  五页报告（LaTeX 源 + PDF + 报告用图）
experiments/             独立实验框架（train/evaluate/ensemble + configs + runs，见上）
artifacts/
  data_cleaning/         清洗清单、类别映射、分集计数、校验记录
  baseline/              各模型权重、config、history、学习曲线
  final_evaluation/      选模记录、测试结果、混淆矩阵、预测图集
plantseg/                本地数据（gitignore；运行时自动下载）
```

## 复现环境

原环境：NVIDIA GeForce RTX 4050 Laptop GPU、Python 3.11.16、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128。逐组的软件版本、随机种子（42）与训练参数见 `artifacts/baseline/*/config.json`。跨硬件或软件版本可能出现细微数值差异。
