import json

def analyze_confidence(file_path):
    correct_confidences = []
    incorrect_confidences = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                conf = data.get("confidence", 0.0)
                
                if data.get("is_correct"):
                    correct_confidences.append(conf)
                else:
                    incorrect_confidences.append(conf)
            except json.JSONDecodeError:
                continue

    # 计算平均值
    avg_correct = sum(correct_confidences) / len(correct_confidences) if correct_confidences else 0
    avg_incorrect = sum(incorrect_confidences) / len(incorrect_confidences) if incorrect_confidences else 0

    print("📊 ======== Confidence 数据分布分析 ========")
    print(f"✅ 预测【正确】的样本数: {len(correct_confidences)}")
    print(f"✅ 预测【正确】的平均 Confidence: {avg_correct:.4f}\n")
    
    print(f"❌ 预测【错误】的样本数: {len(incorrect_confidences)}")
    print(f"❌ 预测【错误】的平均 Confidence: {avg_incorrect:.4f}")
    print("==============================================")

# 替换为你的 JSONL 结果文件路径
file_path = "/data/xiyan.zhao/work/LLaVA-NeXT/result/baseline_emoset_onlybox.jsonl" 
analyze_confidence(file_path)