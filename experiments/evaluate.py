"""AIP304 CW2 测试集评估入口（选模后单独调用，保证不泄漏测试集）。

用法：
    python experiments/evaluate.py --run-dir experiments/runs/M4_resnet50_randaug
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from common import data, engine, metrics, models

ROOT = Path(__file__).resolve().parents[1]


def load_run(run_dir):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(
        run_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    return run_dir, config, checkpoint


def evaluate_split(model, loader, frames_split, device, num_classes, use_amp):
    criterion = nn.CrossEntropyLoss()
    loss, y_true, y_pred, probs = engine.evaluate(
        model, loader, criterion, device, use_amp=use_amp
    )
    report = metrics.calculate_metrics(y_true, y_pred, list(range(num_classes)))
    report["loss"] = loss

    frame = frames_split.copy()
    frame["predicted"] = y_pred
    frame["score"] = probs.max(axis=1)
    return report, y_true, y_pred, probs, frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    run_dir, config, checkpoint = load_run(args.run_dir)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and args.device != "cpu"
        else "cpu"
    )
    engine.set_seed(int(config.get("seed", 42)))

    num_classes = int(config["num_classes"])
    architecture = config["architecture"]
    model, _ = models.build_model(architecture, None, num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    mean = config.get("normalization_mean", [0.485, 0.456, 0.406])
    std = config.get("normalization_std", [0.229, 0.224, 0.225])
    _, eval_transform = data.build_transforms(config, mean, std)
    clean_df, _, class_names, num_classes, data_dir, _ = data.load_manifest(ROOT)
    loaders, frames = data.build_loaders(
        config, clean_df, data_dir, eval_transform, eval_transform, int(config.get("seed", 42))
    )

    use_amp = bool(config.get("use_amp", False))
    out_dir = run_dir / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    for split in ("val", "test"):
        report, y_true, y_pred, probs, frame = evaluate_split(
            model, loaders[split], frames[split], device, num_classes, use_amp
        )
        comparison_rows.append(
            {"experiment": config["experiment"], "split": split, **report}
        )

        cols = ["record_id", "relative_path", "class_id", "predicted", "score"]
        frame[cols].to_csv(
            out_dir / f"{split}_predictions.csv", index=False, encoding="utf-8-sig"
        )

        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
            out_dir / f"{split}_confusion_matrix.csv", encoding="utf-8-sig"
        )

        rep = classification_report(
            y_true, y_pred, labels=list(range(num_classes)),
            target_names=class_names, output_dict=True, zero_division=0,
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
    print("\n=== 测试集结果 ===", flush=True)
    print(f"Macro-F1      : {test_row['macro_f1']:.4f}", flush=True)
    print(f"准确率         : {test_row['accuracy']:.4f}", flush=True)
    print(f"平衡准确率     : {test_row['balanced_accuracy']:.4f}", flush=True)
    print(f"产物目录       : {out_dir}", flush=True)


if __name__ == "__main__":
    main()
