# -*- coding: utf-8 -*-
"""
姿态分类评测模块
================
对比模型分类结果与人工标注，计算分类准确率、混淆矩阵、各类别精确率/召回率。

用法:
    python evaluator.py --pred data/reports/classification_xxx.csv --gold data/gold_labels.json
"""
import json
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

POSE_CLASSES = ["站姿", "坐姿", "躺姿", "无法识别"]


def load_predictions(csv_path: str) -> Dict[str, str]:
    """从分类结果 CSV 加载预测结果: {文件名: 分类}"""
    preds = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("图片", "").strip()
            cat = row.get("分类", "").strip()
            if name and cat:
                preds[name] = cat
    return preds


def load_gold_labels(json_path: str) -> Dict[str, str]:
    """加载人工标注: {文件名: 真实分类}"""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_confusion_matrix(
    preds: Dict[str, str], gold: Dict[str, str]
) -> Tuple[List[List[int]], List[str]]:
    """计算混淆矩阵"""
    labels = POSE_CLASSES
    matrix = [[0] * len(labels) for _ in range(len(labels))]
    label_idx = {l: i for i, l in enumerate(labels)}

    for name, true_label in gold.items():
        if name not in preds:
            continue
        pred_label = preds[name]
        if true_label in label_idx and pred_label in label_idx:
            matrix[label_idx[true_label]][label_idx[pred_label]] += 1
    return matrix, labels


def compute_metrics(matrix: List[List[int]], labels: List[str]) -> Dict:
    """计算精确率、召回率、F1"""
    n = len(labels)
    results = {}
    total_correct = 0
    total = 0

    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(n)) - tp
        fn = sum(matrix[i][j] for j in range(n)) - tp
        total_correct += tp
        total += sum(matrix[i])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[i]),
        }

    accuracy = total_correct / total if total > 0 else 0.0
    return {"accuracy": round(accuracy, 4), "per_class": results, "total": total}


def print_report(metrics: Dict, matrix: List[List[int]], labels: List[str]):
    """打印评测报告"""
    print("\n" + "=" * 60)
    print("姿态分类评测报告")
    print("=" * 60)
    print(f"总样本数: {metrics['total']}")
    print(f"整体准确率: {metrics['accuracy'] * 100:.1f}%")
    print("\n各类别指标:")
    print(f"{'类别':<8} {'精确率':>8} {'召回率':>8} {'F1':>8} {'样本数':>6}")
    print("-" * 45)
    for label, m in metrics["per_class"].items():
        print(f"{label:<8} {m['precision']*100:>7.1f}% {m['recall']*100:>7.1f}% "
              f"{m['f1']*100:>7.1f}% {m['support']:>6}")

    print("\n混淆矩阵 (行=真实, 列=预测):")
    header = " " * 10 + "".join(f"{l:>8}" for l in labels)
    print(header)
    for i, label in enumerate(labels):
        row = f"{label:<10}" + "".join(f"{matrix[i][j]:>8}" for j in range(len(labels)))
        print(row)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="姿态分类评测")
    parser.add_argument("--pred", required=True, help="分类结果 CSV 文件路径")
    parser.add_argument("--gold", required=True, help="人工标注 JSON 文件路径")
    parser.add_argument("--output", help="评测报告输出路径 (JSON)")
    args = parser.parse_args()

    preds = load_predictions(args.pred)
    gold = load_gold_labels(args.gold)

    # 只评测两者都有的图片
    common = set(preds.keys()) & set(gold.keys())
    print(f"预测文件: {len(preds)} 条, 标注文件: {len(gold)} 条, 共同: {len(common)} 条")

    preds_common = {k: preds[k] for k in common}
    gold_common = {k: gold[k] for k in common}

    matrix, labels = compute_confusion_matrix(preds_common, gold_common)
    metrics = compute_metrics(matrix, labels)
    print_report(metrics, matrix, labels)

    if args.output:
        report = {
            "metrics": metrics,
            "confusion_matrix": matrix,
            "labels": labels,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n评测报告已保存: {args.output}")


if __name__ == "__main__":
    main()
