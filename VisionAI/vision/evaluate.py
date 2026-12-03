"""Evaluate paired held-out labels, or binary mask pixels encoded as 0 and 1."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    jaccard_score,
    f1_score,
)


def evaluate(frame, segmentation=False):
    pair = frame[["truth", "prediction"]]
    if pair.empty or pair.isna().any().any():
        raise ValueError("Every row needs truth and prediction.")
    truth, pred = (pair[k].astype(str) for k in pair.columns)
    labels = sorted(set(truth) | set(pred))
    if segmentation:
        if not set(labels) <= {"0", "1"}:
            raise ValueError("Binary masks require 0 and 1 labels.")
        if "1" not in labels:
            raise ValueError(
                "No foreground pixels in either mask; overlap is undefined."
            )
        metrics = {
            "Foreground IoU": jaccard_score(truth, pred, pos_label="1"),
            "Foreground Dice": f1_score(truth, pred, pos_label="1"),
        }
    else:
        p, r, f, _ = precision_recall_fscore_support(
            truth, pred, average="macro", zero_division=0
        )
        metrics = {
            "Accuracy": accuracy_score(truth, pred),
            "Macro precision": p,
            "Macro recall": r,
            "Macro F1": f,
        }
    return metrics, pd.DataFrame(
        confusion_matrix(truth, pred, labels=labels), index=labels, columns=labels
    )
