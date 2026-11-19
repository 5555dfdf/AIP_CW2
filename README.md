# AIP304 Coursework 2 · PlantSeg 图片分类

Option 1：用单张 RGB 图像识别 43 个「植物 + 病害」类别。现有结果来自 [AIP_CW2.ipynb](AIP_CW2.ipynb)；训练和最终测试均已完成。

| 实验 | 验证 Macro-F1 | 测试 Macro-F1 | 测试准确率 | 测试平衡准确率 |
| --- | ---: | ---: | ---: | ---: |
| M0：多数类 | 0.0032 | 0.0034 | 8.00% | 2.33% |
| M1：只训练最后一层 | 0.6272 | 0.5598 | 60.38% | 55.08% |
| M2：微调 ResNet-18 | 0.6218 | 0.6091 | 65.00% | 60.44% |
| M3：微调 + 类别加权 | 0.6423 | 0.5943 | 65.50% | 60.93% |

第 6 轮的 M3 按验证 Macro-F1 选定；M2 在最终测试上的 Macro-F1 更高。详见 [测试结果](artifacts/final_evaluation/test_comparison.csv)和[结果记录](artifacts/final_evaluation/report_results_notes.md)。

## 在 Colab 或 Kaggle 复现

1. 打开 [Google Colab](https://colab.research.google.com/) 或 [Kaggle](https://www.kaggle.com/code)，创建空白 Notebook。建议选 GPU；只做权重推理也可以用 CPU。Kaggle 需要开启 Internet。
2. 在新 cell 运行：

```python
!git clone --depth 1 https://github.com/5555dfdf/AIP_CW2.git
%cd AIP_CW2
!python reproduce.py
```

脚本使用环境自带的配套 PyTorch/torchvision，以及 NumPy、pandas、Pillow、scikit-learn、matplotlib 和 IPython；Colab 和 Kaggle 的常规 Python 环境通常已安装。不要单独升级 torch 或 torchvision，以免破坏版本配对。

脚本从 Zenodo 下载并校验约 1.06 GB 的官方 PlantSeg v7 ZIP，然后解压本实验所需的 RGB 图片和元数据。它校验清洗清单、类别映射和三个正式权重，用 notebook 的第 8–12、22–24 节重出分布图、训练样本图、测试结果、混淆矩阵和预测示例。测试表在 `reproduced/artifacts/final_evaluation/test_comparison.csv`，最后打印每个指标与仓库参考表的数值差。跨硬件或软件版本可能有细微数值差别。再次运行时用 `--output reproduced_2` 创建新输出目录，已有 ZIP 会复用。

可在第二个 cell 显示重出的图表：

```python
from IPython.display import Image, display
display(Image(filename="reproduced/artifacts/final_evaluation/prediction_gallery.png"))
```

如要从 ImageNet 权重完整重训三组模型，建议用 GPU：

```python
!python reproduce.py --mode train --output reproduced_train
```

完整模式沿用清洗清单，每组训练 20 轮，跳过两轮试跑；运行第 13、16–21 节后再选模和测试。原环境为 RTX 4050 Laptop GPU、Python 3.11.16、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128，三组实际训练合计约 47 分钟，云端耗时因硬件而异。逐组的软件版本、随机种子和训练参数见 `artifacts/baseline/*/config.json`。

## 数据与实验协议

- 数据：[PlantSeg v7](https://doi.org/10.5281/zenodo.17719108)。仓库不分发原始 ZIP、原始图片或含原图的图集。[版本与校验记录](artifacts/data_cleaning/release_verification.json)记录了 ZIP、元数据和 4,349 张候选图的核验。
- 将文件或解码后 RGB 像素完全相同的记录合并，排除每个重复组的所有成员。保留原有划分：训练 2,780 张、验证 440 张、测试 800 张，各覆盖全部 43 类。Notebook 第 2–6 节包含清洗代码。近重复尚未核查。
- 所有模型共用冻结后的 `clean_manifest.csv` 和 `class_mapping.csv`。模型输入只用 RGB 图像。用验证 Macro-F1 选择配置和轮次，配置锁定后才使用测试集。
- M1、M2、M3 从相同 ImageNet 权重和同样的分类层初始化规则开始。M3 只在 M2 的基础上加入按训练集频数计算的类别加权损失。未定义的类别指标记为 0。
