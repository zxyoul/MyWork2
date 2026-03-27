import pandas as pd
import json
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


jsonl_file = "/data/xiyan.zhao/work/LLaVA-NeXT/result/latents_8.jsonl"

import json

def calc_accuracy(jsonl_path):
    total = 0
    correct = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)

            # 跳过异常样本
            if "error" in rec:
                continue

            gt = rec["gt_category"]
            pred = rec["pred_label_name"]

            total += 1
            if pred == gt:
                correct += 1

    acc = correct / total if total > 0 else 0.0
    print(f"Total samples: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.4f}")

    return acc

def calculate_metrics(file_path):
    print(f"正在读取结果文件: {file_path} ...")
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    if df.empty:
        print("错误: 文件为空或读取失败。")
        return

    y_true = df['ground_truth'].astype(str).str.strip().str.title()
    y_pred = df['prediction'].astype(str).str.strip().str.title()
    
    acc = accuracy_score(y_true, y_pred)
    print("\n" + "="*40)
    print(f"总体准确率 (Accuracy): {acc:.4f} ({df['is_correct'].sum()}/{len(df)})")
    print("="*40 + "\n")

    print("详细分类指标:")
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    print(report)
    
    labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    print("\n混淆矩阵 (Confusion Matrix):")
    header = "True \\ Pred"
    print(f"{header:<15}", end="")
    for label in labels:
        print(f"{label[:4]:>6}", end="")
    print()
    
    for i, row in enumerate(cm):
        print(f"{labels[i]:<15}", end="")
        for val in row:
            print(f"{val:>6}", end="")
        print()
        
    print("\n" + "="*40)
    print("混淆分析 (错误样本示例):")
    errors = df[df['is_correct'] == False]
    if not errors.empty:
        error_counts = errors.groupby(['ground_truth', 'prediction']).size().reset_index(name='count')
        error_counts = error_counts.sort_values('count', ascending=False).head(5)
        
        print("Top 5 最常犯的错误 (True -> Pred):")
        for _, row in error_counts.iterrows():
            print(f"  {row['ground_truth']} -> {row['prediction']}: {row['count']} 次")
    else:
        print("恭喜！没有错误样本。")



from collections import defaultdict

def calc_per_class_accuracy(jsonl_path):
    stats = defaultdict(lambda: {"correct": 0, "total": 0})

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" in rec:
                continue

            gt = rec["gt_category"]
            pred = rec["pred_label_name"]

            stats[gt]["total"] += 1
            if pred == gt:
                stats[gt]["correct"] += 1

    print("Per-class accuracy:")
    for cls, v in sorted(stats.items()):
        acc = v["correct"] / v["total"] if v["total"] > 0 else 0.0
        print(f"{cls:12s}  {v['correct']:4d}/{v['total']:4d}  acc={acc:.4f}")

    return stats


if __name__ == "__main__":
    calculate_metrics(jsonl_file) 