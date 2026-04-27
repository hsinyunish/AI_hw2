#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    order = sorted(range(len(y_score)), key=lambda i: y_score[i], reverse=True)
    positives = sum(y_true)
    if positives == 0:
        return 0.0
    hit = 0
    ap = 0.0
    for rank, idx in enumerate(order, start=1):
        if y_true[idx]:
            hit += 1
            ap += hit / rank
    return ap / positives


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        if tp == 0 and fp == 0 and fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def evaluate(pred_rows: list[dict[str, str]], gt_rows: list[dict[str, str]]) -> dict[str, float]:
    pred_by_id = {row["id"]: row for row in pred_rows}
    y_true_role = []
    y_pred_role = []
    y_true_wolf = []
    y_pred_wolf = []

    missing_ids = [row["id"] for row in gt_rows if row["id"] not in pred_by_id]
    if missing_ids:
        raise ValueError(f"Prediction file is missing ids, e.g. {missing_ids[:5]}")

    for gt in gt_rows:
        pred = pred_by_id[gt["id"]]
        y_true_role.append(gt["role"])
        y_pred_role.append(pred["role"])
        y_true_wolf.append(int(float(gt["wolf_score"]) >= 0.5))
        y_pred_wolf.append(float(pred["wolf_score"]))

    return {
        "macro_f1": macro_f1(y_true_role, y_pred_role),
        "average_precision": average_precision(y_true_wolf, y_pred_wolf),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate public predictions for HW2")
    parser.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="Prediction CSV, e.g. public_predictions.csv",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=Path("/tmp2/b12902005/AI/hw2/Werewolf_Prediction_Dataset/public/roles_with_gt.csv"),
        help="Ground-truth CSV for the public split",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate(load_csv(args.pred), load_csv(args.gt))
    print(f"Public Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Public AP: {metrics['average_precision']:.4f}")


if __name__ == "__main__":
    main()
