import os
import json
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# ================= 🚨 配置区 (请修改这里) 🚨 =================
TEST_JSON_PATH = "/data/xiyan.zhao/work/dataset/EMOSET/test.json" 

EMOSET_BASE_DIR = "/data/xiyan.zhao/work/dataset/EMOSET" 

OUTPUT_JSON = "/data/xiyan.zhao/work/dataset/EMOSET/test_havebox.json"

TEXT_PROMPT = "person . main subject . focal object ." 
MODEL_ID = "/data/xiyan.zhao/work/model/Grounding_DINO"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =========================================================

print("⏳ 正在加载 Grounding DINO 模型...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()
print("✅ 模型加载完毕！")

# 1. 读取你的 test.json
print(f"📖 正在读取 {TEST_JSON_PATH} ...")
with open(TEST_JSON_PATH, "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"🎯 共发现 {len(test_data)} 个测试样本，开始精准提取！")

# 用于保存结果的字典
results_dict = {}


for item in tqdm(test_data):
    emotion_label = item[0]       # 例如: "awe"
    rel_img_path = item[1]        # 例如: "image/awe/awe_06628.jpg"
    rel_anno_path = item[2]       # 例如: "annotation/awe/awe_06628.json"
    
    abs_img_path = os.path.join(EMOSET_BASE_DIR, rel_img_path)
    
    try:
        if not os.path.exists(abs_img_path):
            print(f"\n⚠️ 找不到图片: {abs_img_path}")
            results_dict[rel_img_path] = None
            continue

        image = Image.open(abs_img_path).convert("RGB")
        
        inputs = processor(images=image, text=TEXT_PROMPT, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
            
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.3,       # 过滤掉低于 0.3 置信度的框
            text_threshold=0.3,  
            target_sizes=[image.size[::-1]]
        )[0]
        
        boxes = results["boxes"]
        scores = results["scores"]
        
        if len(boxes) > 0:
            # 取置信度最高的主体
            best_idx = scores.argmax()
            best_box = boxes[best_idx].cpu().numpy().tolist()
            
            # 🚨 核心：直接用 test.json 里的相对路径作为 Key！
            results_dict[rel_img_path] = best_box
        else:
            results_dict[rel_img_path] = None
            
    except Exception as e:
        print(f"\n❌ 处理图片 {rel_img_path} 时崩溃: {e}")
        results_dict[rel_img_path] = None

# 3. 保存最终的 JSON 文件
print(f"\n💾 正在保存结果到 {OUTPUT_JSON} ...")
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results_dict, f, indent=4)

print("🎉 全部处理完成！")