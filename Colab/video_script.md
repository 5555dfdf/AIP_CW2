# AIP304 CW2 英文视频稿 · Google Colab

目标成片 **2:35–2:45**，上限 **3:00**。英文旁白约 250 词，另留时间运行推理、停留在结果画面和念组员姓名。每位组员都需出镜，旁白期间保留人脸画中画。

| 时间 | 画面 | 操作 |
| --- | --- | --- |
| 0:00–0:25 | 标题和人脸 | 显示 Option 1、所有姓名和学号，口头介绍成员。 |
| 0:25–0:55 | 训练样例和数据划分 | 显示三张训练图，突出 2,780 / 440 / 800。 |
| 0:55–1:40 | Colab 第 30 节 | 点运行，保留测试图片、模型从权重加载后给出的标签与分数。 |
| 1:40–2:15 | 第 27 节结果表和第 29 节学习曲线 | 聚焦 M6 和第 21 轮标记。 |
| 2:15–2:40 | 第 29 节错分图和人脸 | 指出最常见的错误，说明近重复这一局限。 |

### 0:00–0:25 · 问题和选题

> We chose Option One, CNN image classification. From one RGB photograph, our system predicts both the plant host and the disease, from forty-three possible categories. Small lesions and similar symptoms make those categories hard to tell apart. Our team members are [names and student IDs].

### 0:25–0:55 · 数据与训练

> We trained our models in Google Colab on a Tesla T4. We used PlantSeg version seven and kept its original data split. We checked file hashes and decoded pixel hashes, then removed every member of each exact duplicate group. We retained just over four thousand images, including eight hundred for testing.

### 0:55–1:40 · 现场推理

> I'll run the inference cell in Colab. It loads the M6 checkpoint from epoch twenty-one. This photo came from our held-out test set. Its recorded label is citrus canker.

*[点运行，等图片和输出显示。按屏幕显示的标签和分数读。]*

> The model predicts [displayed label], with a top softmax score of [displayed score]. That score tells us how strongly the model preferred this class for this image.

### 1:40–2:15 · 主要结果

> M6 had the highest validation macro-F1, so we selected it for final evaluation. It uses ResNet-50 at three hundred and eighty-four pixels with MixUp and CutMix. It correctly classified six hundred and forty-seven of eight hundred test images and achieved a macro-F1 of zero point seven eight one. Macro-F1 gives each class equal weight.

### 2:15–2:40 · 错误和局限

> Our most frequent error was predicting corn northern leaf blight for images of corn gray leaf spot. One limitation is that we checked for exact duplicates. Cropped or slightly altered copies could still appear across splits. We would screen for near-duplicates before training again.

### 录制准备

1. 在 Google Colab 打开 [提交版 Notebook](AIP_CW2_Colab_submission.ipynb)。向运行时上传这一轮训练的 [M6 权重](best_model.pt)、[选模记录](all_models_selection.json)和[演示图片](citrus_canker_352.jpg)，保留原文件名。
2. 试跑一次第 30 节。用 Colab 权重在工作区验证的结果是 citrus canker，top softmax 分数为 0.8264。正式台词照 Colab 现场实际显示读。
3. 按顺序准备三个画面：结果表、学习曲线、错分图。录制后核对时长、姓名和学号，以及每位组员是否出镜。
