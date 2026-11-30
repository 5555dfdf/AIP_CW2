"""评价指标：与主 notebook 的 calculate_metrics 保持一致。"""

from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
)


def calculate_metrics(y_true, y_pred, labels, zero_division=0):
    """返回 macro_f1 / accuracy / balanced_accuracy 字典。"""
    return {
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=zero_division,
        ),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
