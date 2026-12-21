"""毕设实验评估脚本：计算准确率、Macro-F1、Cohen's Kappa 与原文引句核验率。"""

import argparse
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.storage import MediaStorage


def compute_metrics(y_true, y_pred):
    n = len(y_true)
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n if n else 0.0
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append((lbl, prec, rec, f1, tp + fn))
    macro_f1 = sum(x[3] for x in f1s) / len(f1s) if f1s else 0.0

    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    pe = sum((c_true[l] / n) * (c_pred[l] / n) for l in labels) if n else 0.0
    kappa = (acc - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0
    return acc, macro_f1, kappa, f1s


def main() -> None:
    parser = argparse.ArgumentParser(description="评估多智能体抽取结果与人工金标准的一致性")
    parser.add_argument("--db", default="outputs/media_mining.db", help="SQLite 数据库路径")
    parser.add_argument("--run-id", default="", help="指定运行批次 ID（默认取最新一次）")
    parser.add_argument("--gold", default="eval/gold_sample_template.csv", help="人工精标 CSV 路径")
    args = parser.parse_args()

    storage = MediaStorage(db_path=args.db)
    runs = storage.load_runs()
    if runs.empty:
        print("数据库中尚无运行记录，请先执行 python main.py")
        sys.exit(1)

    run_id = args.run_id or str(runs.iloc[0]["run_id"])
    preds = storage.load_extractions(run_id)
    gold = pd.read_csv(args.gold)

    merged = pd.merge(gold, preds, on="doc_id", how="inner")
    if merged.empty:
        print("未匹配到任何共同 doc_id，请检查金标准文件与预测批次。")
        sys.exit(1)

    y_true = merged["gold_sentiment_label"].astype(str).str.lower().tolist()
    y_pred = merged["sentiment_label"].astype(str).str.lower().tolist()
    acc, mf1, kappa, f1s = compute_metrics(y_true, y_pred)
    quote_rate = float(merged["quote_verified"].mean())

    print(f"=== 评估报告 | Run ID: {run_id} | 匹配样本数: {len(merged)} ===")
    print(f"Accuracy (情感倾向准确率):       {acc:.4f}")
    print(f"Macro-F1 (宏平均 F1):            {mf1:.4f}")
    print(f"Cohen's Kappa (人机一致性):      {kappa:.4f}")
    print(f"Evidence Quote Verify Rate:      {quote_rate:.4f}")
    print("\n分类明细 (label | precision | recall | f1 | support):")
    for lbl, prec, rec, f1, sup in f1s:
        print(f"  {lbl:<10s} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {sup}")


if __name__ == "__main__":
    main()
