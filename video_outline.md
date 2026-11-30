# AIP304 CW2 · 视频录制大纲（Option 1）

> 目标成片 **2:45**（硬上限 3:00，留 15 秒缓冲）
> 语言：英文旁白（报告是英文，评分人按英文材料对照）
> 旁白约 340 词 ≈ 2:25 净口语时间，加演示停顿与转场正好 2:45

---

## 0. 先对齐任务书的硬性要求（§6.4 / §1.2）

| 要求 | 本大纲里怎么满足 |
| --- | --- |
| ≤ 3 分钟 | 设计 2:45，五段结构，每段单独录、单独掐表 |
| 说明问题 | S1：单张照片 → 寄主 + 病害，田间人工诊断不可扩展 |
| **演示一次真实推理** | S3：现场加载 checkpoint，对 held-out 图做单图预测（不是放图） |
| **给出一个重要结果** | S4：M3 测试 macro-F1 0.594 / 准确率 65.5%，对比 M0 的 8.0% |
| **讨论一个局限** | S5：精确去重做了，近重复没查 |
| 出镜 + 讲解时露脸 | 讲解全程画中画（右下角）或全屏口播；三人各出镜一段 |
| 声明所选 option + 报组员 | S1 第一句就说 Option 1，并念出全体姓名与学号 |

---

## 1. 分镜表

| 时间 | 出镜 | 屏幕画面 | 动作 / 要点 |
| --- | --- | --- | --- |
| **0:00–0:25** | 组员 A（全屏口播） | 标题卡：课题名 + "Option 1: CNN Image Classification" + 三人姓名学号 | 一句话讲问题，一句话讲任务，明确说 "We chose Option One"，念组员 |
| **0:25–0:55** | 组员 A（画中画） | `report/figures/class_frequencies.png` + 划分表（2780/440/800） | 讲九个寄主、43 类、官方 70/10/20；讲审计：字节+RGB 双哈希、并查集、整组剔除、329 张出局、4,020 张保留 |
| **0:55–1:40** | 组员 B（画中画） | **现场推理**：notebook 单元 24 结尾的 `predict_final_image`，或预热的 `demo` 单元 | 先成功例（citrus canker, 1.000），再失败例（tomato bacterial leaf spot → apple scab, 0.997），点明"高分 ≠ 正确" |
| **1:40–2:15** | 组员 C（画中画） | 结果表（M0–M3 四行）+ `artifacts/baseline/M3_weighted/learning_curves.png`（虚线标 epoch 6） | 讲主结果；讲一次只改一个因素的受控对比；主动说清 class weighting 在测试 macro-F1 上没兑现 |
| **2:15–2:50** | 组员 C（全屏口播） | 左侧：残影式小图（混淆矩阵缩略）；右侧：结尾卡 | 讲一条局限 → 讲为什么不做 Option 2 → 一句收尾 |

> 转场不要花哨，直接硬切；每段之间留 0.5 秒静帧，方便后期拼接。

---

## 2. 完整旁白稿（可直接照读）

**S1 · 0:00–0:25 · 组员 A（全屏）**

> In the field, plant diseases are still diagnosed by eye, one leaf at a time — that does not scale. Our task is to name the plant and the disease from a single photograph. We chose **Option One**: closed-set classification over forty-three host–disease classes. Team: [Name 1, ID], [Name 2, ID], [Name 3, ID].

**S2 · 0:25–0:55 · 组员 A（屏幕分享）**

> We keep the nine prescribed hosts and the original seventy-ten-twenty split. Before any model, we audited the data: a SHA-256 of every file, and of its decoded RGB pixels; duplicates merged across both hashes; and every member of a duplicate group removed, including groups that crossed splits. Three hundred and twenty-nine images went out, four thousand and twenty stayed, and all forty-three classes survive in every split.

**S3 · 0:55–1:40 · 组员 B（现场推理）**

> This is working inference, not a replay of training. We load the selected checkpoint — epoch six, chosen on validation — and predict a photograph the model has never seen.
>
> *[点运行]* Citrus canker, probability one point zero.
>
> Now the honest version. This leaf is tomato bacterial leaf spot. The model says **apple scab**, with probability zero point nine nine seven. High confidence is not correctness — and that is exactly what our error analysis is for.

**S4 · 1:40–2:15 · 组员 C（结果表 + 学习曲线）**

> One result we care about. The majority baseline gets eight percent accuracy. Our selected model gets sixty-five point five percent accuracy, and a test macro-F1 of zero point five nine four. We changed one factor at a time: class weighting lifted validation macro-F1 by two points, but the gain did not carry over to the test macro-F1 — the unweighted model scored higher there. We report that as it is, because the final model was fixed before the test set was opened.

**S5 · 2:15–2:50 · 组员 C（全屏）**

> One limitation: we removed exact duplicates, but we did not check near-duplicates. And we costed **Option Two**, then declined it. On our audited subset it keeps only twenty-five known classes, discards forty-one percent of the training images, and leaves as few as two to thirty-three validation examples per unknown class. AUOSCR at that sample size would be sampling noise, not evidence — so we put the same rigour into Option One instead.

---

## 3. Option 2 那一段：可以说什么、别说什么

**要守住的三句话：**

1. **决策有依据**——数字摆出来（25 个 known 类、41% 训练图被丢、每类 2–33 张验证样本、5–32 张测试样本），证明你看过 §4.2 与 §5.1，而不是没读题。
2. **原因是"测不准"而非"做不动"**——AUOSCR 在这么小的 unknown 支持度上方差会盖过效应量，任务书自己也要求 3 seeds × 2 assignments × 12 次独立训练，就是为了压这个方差。
3. **落点是"同样的严谨度"**——把同样的精力投到审计、去重、防泄漏和受控对比上，而不是"省事"。

**坚决不要说的：**

- ❌ "没时间 / 太难 / 组员不想做" —— 听起来像借口，而且暗示你对评分标准做了成本权衡。
- ❌ "Option 2 不好" —— 只说"在我们的子集规模下给不出可信结论"。
- ❌ 超过 25 秒 —— 这是收尾段，主轴还是 Option 1 的结果；讲长了评分人会以为你在解释为什么没选另一个题。

> 一句话版本（如果现场超时，只保留这句）：
> *"We costed Option Two: twenty-five known classes, forty-one percent of training images discarded, and two to thirty-three validation examples per unknown class — AUOSCR there would be sampling noise, so we invested the same rigour in Option One."*

---

## 4. 录制前要准备好的东西（按这个顺序）

1. **把 notebook 预先 Run all 到最后**，确认 `predict_final_image` 可调用、`selected_name == "M3_weighted"`。录制时**绝不要**现场跑下载/解压/训练单元。
2. 准备一个**只做演示的小单元**（放在 notebook 末尾，或单独 `demo.ipynb`），避免现场等 import：
   ```python
   # 可选：top-3 版本，比 predict_final_image 更有说服力
   def predict_topk(image_path, k=3):
       network = load_final_model(selected_name)
       with Image.open(image_path) as image:
           tensor = eval_transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
       with torch.inference_mode():
           probs = network(tensor).softmax(dim=1)[0]
       top = probs.topk(k)
       return [(class_names[int(i)], float(p)) for p, i in zip(top.values, top.indices)]
   ```
   保底方案：直接用现成的 `predict_final_image`，零代码风险。
3. **演示用图**（都在 `plantseg/images/test/`，且都在 `prediction_gallery.csv` 里）：
   - 成功例：`citrus_canker_352.jpg` → citrus canker，1.000
   - 失败例：`tomato_bacterial_leaf_spot_71.jpg` → 预测 apple scab，0.9972
4. **窗口布局**：终端/notebook 字号调到 18–20 pt，缩放 125%；打开的三个标签页固定为「学习曲线 → 推理 → 结果表」。
5. **设备**：外接麦克风或带麦耳机；1080p 30fps；画中画放右下角，人脸占画面 1/4 左右，背景干净。

---

## 5. 建议的录制流程

1. 三段分开录（A / B / C），每人 2–3 条 take，选最好的一条，后期硬切拼接。
2. 每段开头留 1 秒静默、结尾留 1 秒，方便掐点。
3. 先录 S3（最易出错：现场推理），确认真实耗时；若整体超 2:55，优先压缩 S2 的审计细节。
4. 成片加英文字幕（自动生成后人工校对类别名，尤其 "macro-F1"、"AUOSCR"、"citrus canker"）。
5. 导出前掐表核对：**成片时长、组员是否各出现一次、Option 1 是否被明确说出**。

---

## 6. 组员分工（按人数套用）

**三人版（默认）**

| 段落 | 负责人 | 承担内容 |
| --- | --- | --- |
| S1–S2 | A | 问题、任务、Option 声明、数据审计与协议 |
| S3 | B | 现场推理演示（成功 + 失败两例） |
| S4–S5 | C | 主结果、受控对比、局限、Option 2 取舍 |

**两人版**：A 负责 S1–S2 + S4，B 负责 S3 + S5；仍保证两人各出镜至少一次。

**单人版**：五段都由本人出镜，S3 改成"画中画 + 手部操作键盘"的连续镜头，其余不变；把 S1 的组员介绍改成学号与姓名。

---

## 7. 可能被追问的三个问题（提前备一句）

- **"为什么选 M3 而不是测试更好的 M2？"** → 选模规则在看测试集之前就冻结了；改选就是拿测试集调参，那 0.609 也不再是可信估计。
- **"0.997 的错例能说明什么？"** → 只说明高置信不等于正确，是定性例子；预测图集是刻意挑高分的，不代表错误率。
- **"如果重做，先改什么？"** → 先做近重复检测（感知哈希 / 嵌入近邻），再考虑多 seed 与更强 backbone。

---

## 8. 提交前最后 60 秒检查

- [ ] 成片 ≤ 3:00，实际 2:45 左右
- [ ] S1 明确说出 "Option 1" 与全体姓名 / 学号
- [ ] S3 是真的现场推理（有加载、有输出、有分数）
- [ ] 有且只有一个局限被讲清楚（近重复）
- [ ] Option 2 段落 ≤ 25 秒，且只用"测不准"这一条理由
- [ ] 报告 PDF 里的 Option 声明、组员信息与视频一致
