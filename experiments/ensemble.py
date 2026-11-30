"""多模型 softmax 平均集成（ensemble）。

对每个 run 目录加载 best_model.pt，分别算 val/test 的 softmax 概率，
平均后取 argmax 作为集成预测。各模型分辨率可不同（各自用各自 config 的 transform），
样本顺序由同一份冻结清单保证一致。

用法：
    python experiments/ensemble.py --run-dirs experiments/runs/M5_resnet50_randaug_mixup experiments/runs/M6_resnet50_384_randaug_mixup
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

from common import data, engine, metrics, models

ROOT = Path(__file__).resolve().parents[1]


def load_model(run_dir, device):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(
        run_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    model, _ = models.build_model(
        config["architecture"], None, int(config["num_classes"]), pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, config


def collect_probs(model, config, clean_df, data_dir, device, seed):
    mean = config.get("normalization_mean", [0.485, 0.456, 0.406])
    std = config.get("normalization_std", [0.229, 0.224, 0.225])
    _, eval_transform = data.build_transforms(config, mean, std)
    loaders, frames = data.build_loaders(
        config, clean_df, data_dir, eval_transform, eval_transform, seed
    )
    use_amp = bool(config.get("use_amp", False))
    criterion = nn.CrossEntropyLoss()

    out = {}
    for split in ("val", "test"):
        _, y_true, _, probs = engine.evaluate(
            model, loaders[split], criterion, device, use_amp=use_amp
        )
        out[split] = (y_true, probs, frames[split])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-name", default=None, help="输出目录名")
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and args.device != "cpu"
        else "cpu"
    )
    seed = 42
    engine.set_seed(seed)

    clean_df, _, class_names, num_classes, data_dir, _ = data.load_manifest(ROOT)
    labels = list(range(num_classes))

    # 每个模型各自算 val/test 概率。
    collected = []
    names = []
    for run_dir in args.run_dirs:
        model, config = load_model(run_dir, device)
        per_split = collect_probs(model, config, clean_df, data_dir, device, seed)
        collected.append(per_split)
        names.append(Path(run_dir).name)

    out_name = args.out_name or ("ensemble_" + "_".join(names))
    out_dir = ROOT / "experiments" / "runs" / out_name / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    for split in ("val", "test"):
        y_true_list = [c[split][0] for c in collected]
        probs_list = [c[split][1] for c in collected]
        frame = collected[0][split][2]

        # 校验所有模型样本顺序一致。
        for yt in y_true_list[1:]:
            assert yt == y_true_list[0], "模型间样本顺序不一致，无法按位置对齐概率。"

        avg_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
        y_pred = avg_probs.argmax(axis=1).tolist()
        y_true = y_true_list[0]

        report = metrics.calculate_metrics(y_true, y_pred, labels)
        comparison_rows.append({"ensemble": out_name, "split": split, **report})

        pred_frame = frame.copy()
        pred_frame["predicted"] = y_pred
        pred_frame["score"] = avg_probs.max(axis=1)
        cols = ["record_id", "relative_path", "class_id", "predicted", "score"]
        pred_frame[cols].to_csv(
            out_dir / f"{split}_predictions.csv", index=False, encoding="utf-8-sig"
        )

        rep = classification_report(
            y_true, y_pred, labels=labels, target_names=class_names,
            output_dict=True, zero_division=0,
        )
        pd.DataFrame(rep).transpose().to_csv(
            out_dir / f"{split}_classification_report.csv", encoding="utf-8-sig"
        )

        print(
            f"[{split}] macro_f1={report['macro_f1']:.4f} "
            f"acc={report['accuracy']:.4f} "
            f"balanced_acc={report['balanced_accuracy']:.4f}",
            flush=True,
        )

    pd.DataFrame(comparison_rows).to_csv(
        out_dir / "comparison.csv", index=False, encoding="utf-8-sig"
    )

    test_row = next(r for r in comparison_rows if r["split"] == "test")
    print("\n=== 集成测试集结果 ===", flush=True)
    print(f"成员模型       : {', '.join(names)}", flush=True)
    print(f"Macro-F1       : {test_row['macro_f1']:.4f}", flush=True)
    print(f"准确率          : {test_row['accuracy']:.4f}", flush=True)
    print(f"平衡准确率      : {test_row['balanced_accuracy']:.4f}", flush=True)
    print(f"产物目录        : {out_dir}", flush=True)


if __name__ == "__main__":
    main()
