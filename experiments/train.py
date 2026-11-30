"""AIP304 CW2 独立训练入口。

用法（在 ads305 环境，CW2 目录下）：
    python experiments/train.py --config experiments/configs/m4_resnet50_randaug.json

常用覆盖参数：--epochs 30 --batch-size 8 --image-size 384 --device cpu --name 新名字
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
from PIL import __version__ as _pil_version

from common import data, engine, metrics, models

ROOT = Path(__file__).resolve().parents[1]


def make_run_dir(runs_root, name):
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / name
    number = 1
    while run_dir.exists():
        number += 1
        run_dir = runs_root / f"{name}_{number:02d}"
    run_dir.mkdir(parents=True)
    return run_dir


def capture_env(device):
    return {
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "pillow": _pil_version,
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def build_criterion(config, class_weights):
    loss_name = config.get("loss", "ce")
    if loss_name == "focal":
        return engine.FocalLoss(
            gamma=config.get("focal_gamma", 2.0), weight=class_weights
        )
    return nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.get("label_smoothing", 0.0),
    )


def write_val_artifacts(run_dir, model, loaders, frames, device, config, use_amp):
    """用最佳 checkpoint 重算验证集，写出预测与分类报告。"""
    val_criterion = nn.CrossEntropyLoss()
    val_loss, y_true, y_pred, probs = engine.evaluate(
        model, loaders["val"], val_criterion, device, use_amp=use_amp
    )
    num_classes = config.get("num_classes")
    labels = list(range(num_classes))

    val_frame = frames["val"].copy()
    val_frame["predicted"] = y_pred
    val_frame["score"] = probs.max(axis=1)
    cols = ["record_id", "relative_path", "class_id", "predicted", "score"]
    val_frame[cols].to_csv(
        run_dir / "val_predictions.csv", index=False, encoding="utf-8-sig"
    )

    report = metrics.calculate_metrics(y_true, y_pred, labels)
    report["loss"] = val_loss
    pd.DataFrame(
        [{"experiment": config["experiment"], "split": "val", **report}]
    ).to_csv(run_dir / "val_comparison.csv", index=False, encoding="utf-8-sig")

    from sklearn.metrics import classification_report

    rep = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(rep).transpose().to_csv(
        run_dir / "val_classification_report.csv", encoding="utf-8-sig"
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, dest="batch_size")
    parser.add_argument("--image-size", type=int, dest="image_size")
    parser.add_argument("--num-workers", type=int, dest="num_workers")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", help="覆盖 experiment 名称")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.epochs:
        config["epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.image_size:
        config["image_size"] = args.image_size
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    if args.name:
        config["experiment"] = args.name

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and args.device != "cpu"
        else "cpu"
    )
    seed = int(config.get("seed", 42))
    engine.set_seed(seed)

    clean_df, _, class_names, num_classes, data_dir, checksums = data.load_manifest(ROOT)
    config["num_classes"] = num_classes

    architecture = config["architecture"]
    model, weights = models.build_model(
        architecture, config.get("weights_tag", "DEFAULT"), num_classes
    )
    mean = list(weights.transforms().mean)
    std = list(weights.transforms().std)
    config.setdefault("normalization_mean", mean)
    config.setdefault("normalization_std", std)

    train_transform, eval_transform = data.build_transforms(config, mean, std)
    loaders, frames = data.build_loaders(
        config, clean_df, data_dir, train_transform, eval_transform, seed
    )
    class_weights = data.build_class_weights(
        frames["train"], num_classes, config.get("class_weight_rule", "none")
    )
    if class_weights is not None:
        class_weights = class_weights.to(device)

    criterion = build_criterion(config, class_weights)
    val_criterion = nn.CrossEntropyLoss()

    model = model.to(device)
    prefix = models.head_prefix(architecture)
    backbone_params = [
        p for n, p in model.named_parameters() if not n.startswith(prefix)
    ]
    head_params = [
        p for n, p in model.named_parameters() if n.startswith(prefix)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.get("backbone_lr", 1e-4)},
            {"params": head_params, "lr": config.get("head_lr", 1e-3)},
        ],
        weight_decay=config.get("weight_decay", 1e-4),
    )
    scheduler = engine.build_scheduler(optimizer, config)

    run_dir = make_run_dir(ROOT / "experiments" / "runs", config["experiment"])
    config.update(capture_env(device))
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    epochs = int(config["epochs"])
    patience = int(config.get("early_stop_patience", 0) or 0)
    mixup_alpha = float(config.get("mixup_alpha", 0.0) or 0.0)
    cutmix_alpha = float(config.get("cutmix_alpha", 0.0) or 0.0)
    mix_prob = float(config.get("mix_prob", 0.5))
    bn_mode = config.get("backbone_batchnorm", "train")
    use_amp = bool(config.get("use_amp", False))
    labels = list(range(num_classes))

    print(f"实验：{config['experiment']}", flush=True)
    print(f"架构：{architecture} | 分辨率 {config['image_size']} | 设备 {device}", flush=True)
    print(f"输出目录：{run_dir}", flush=True)
    print(f"训练 {frames['train'].__len__()} / 验证 {frames['val'].__len__()} / 测试 {frames['test'].__len__()} 张", flush=True)

    history = []
    best_f1 = -1.0
    best_epoch = None
    no_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, y_true, y_pred = engine.train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            mix_prob=mix_prob,
            bn_mode=bn_mode,
            use_amp=use_amp,
        )
        train_metrics = metrics.calculate_metrics(y_true, y_pred, labels)
        train_metrics["loss"] = train_loss

        val_loss, y_true, y_pred, _ = engine.evaluate(
            model, loaders["val"], val_criterion, device, use_amp=use_amp
        )
        val_metrics = metrics.calculate_metrics(y_true, y_pred, labels)
        val_metrics["loss"] = val_loss

        history.append(
            {
                "epoch": epoch,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "seconds": time.perf_counter() - epoch_start,
            }
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            tmp = run_dir / "best_model.pt.tmp"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "val_macro_f1": best_f1,
                    "class_names": class_names,
                    "config": config,
                },
                tmp,
            )
            tmp.replace(run_dir / "best_model.pt")
        else:
            no_improve += 1

        pd.DataFrame(history).to_csv(
            run_dir / "history.csv", index=False, encoding="utf-8-sig"
        )

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss={train_metrics['loss']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} | "
            f"val F1={val_metrics['macro_f1']:.4f} | "
            f"val acc={val_metrics['accuracy']:.4f} | "
            f"lr={lr_now:.2e} | "
            f"{history[-1]['seconds']:.1f}s",
            flush=True,
        )

        if scheduler is not None:
            scheduler.step()

        if patience and no_improve >= patience:
            print(f"早停：连续 {patience} 轮验证 F1 未提升。", flush=True)
            break

    elapsed = time.perf_counter() - start_time
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "elapsed_seconds": elapsed,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 用最佳 checkpoint 生成验证集产物。
    checkpoint = torch.load(
        run_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    val_report = write_val_artifacts(
        run_dir, model, loaders, frames, device, config, use_amp
    )

    print(f"\n最佳 epoch：{best_epoch} | 验证 Macro-F1：{best_f1:.4f}", flush=True)
    print(f"验证准确率：{val_report['accuracy']:.4f} | 平衡准确率：{val_report['balanced_accuracy']:.4f}", flush=True)
    print(f"总耗时：{elapsed / 60:.2f} 分钟", flush=True)
    print(f"最佳模型：{run_dir / 'best_model.pt'}", flush=True)
    print(f"下一步评估测试集：python experiments/evaluate.py --run-dir {run_dir}", flush=True)


if __name__ == "__main__":
    main()
