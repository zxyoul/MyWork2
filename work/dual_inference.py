import os
import torch
import copy
import warnings
import pandas as pd
import json
import re
from PIL import Image, ImageDraw
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

warnings.filterwarnings("ignore")

csv_path = "/data/xiyan.zhao/work/dataset/HECO/HECO_Labels_with_split.csv" 
image_root = "/data/xiyan.zhao/work/dataset/HECO/Data"
model_path = "/data/xiyan.zhao/work/model/llava-onevision"
output_file = "/data/xiyan.zhao/work/LLaVA-NeXT/result/dual_base_results.jsonl"

test_size = 0.2  
random_seed = 42

EMOTION_LABELS = [
    "Surprise",   # A
    "Happiness",  # B
    "Sadness",    # C
    "Anger",      # D
    "Fear",       # E
    "Disgust",    # F
    "Excitement", # G
    "Peace"       # H
]

def setup_data(csv_path):
    print(f"正在读取数据: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    test_data = df[df['split'] == 'test'].reset_index(drop=True)
    print(f"测试集大小: {len(test_data)}")
    return test_data

def crop_and_draw(image_path, box):
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"无法读取图片: {image_path}, Error: {e}")
        return None, None
    xmin, ymin, xmax, ymax = box
    # 画红框
    image_global = image.copy()
    draw = ImageDraw.Draw(image_global)
    draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=5)
    # 裁剪双流
    width, height = image.size
    crop_box = (max(0, xmin), max(0, ymin), min(width, xmax), min(height, ymax))
    image_local = image.crop(crop_box)
    return image_global, image_local

def main():
    df_test = setup_data(csv_path)    
    print("正在加载模型...")
    model_name = "llava_qwen"

    #--------------------
    device = "cuda"
    device_map = "auto"
    #--------------------

    llava_model_args = {"multimodal": True}
    overwrite_config = {}
    overwrite_config["image_aspect_ratio"] = "pad"
    overwrite_config["mm_vision_tower"] = "/data/xiyan.zhao/work/model/siglip-so400m-patch14-384/"
    llava_model_args["overwrite_config"] = overwrite_config

    tokenizer, model, image_processor, max_length = load_pretrained_model(
        model_path, None, model_name, 
        device_map=device_map, 
        **llava_model_args
    )
    model.eval()
    
    options_str = "\n".join([f"{chr(65+i)}. {label}" for i, label in enumerate(EMOTION_LABELS)])
    
    print(f"开始推理，结果将保存至: {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f_out:
        
        for idx, row in tqdm(df_test.iterrows(), total=len(df_test)):
            image_filename = row['Image']
            image_path = os.path.join(image_root, image_filename)
            
            try:
                box = (int(float(row['xmin'])), int(float(row['ymin'])), int(float(row['xmax'])), int(float(row['ymax'])))
            except ValueError:
                continue

            img_global, img_local = crop_and_draw(image_path, box)
            if img_global is None: continue 
            images = [img_local, img_global] 
            image_sizes = [img.size for img in images]
            image_tensors = process_images(images, image_processor, model.config)
            image_tensors = [_image.to(dtype=torch.float16, device=device) for _image in image_tensors]

            qs = (
                f"{DEFAULT_IMAGE_TOKEN}\n"
                f"{DEFAULT_IMAGE_TOKEN}\n"
                "The first image shows the full scene with a red bounding box indicating the target person. "
                "The second image is a close-up crop of the target person.\n"
                "Based on the facial expression, body language, and the surrounding context, "
                "what is the emotion of the target person?\n"
                f"Select the best option from the following:\n{options_str}\n"
                "Answer with the option letter ONLY."
            )

            conv = copy.deepcopy(conv_templates["qwen_1_5"])
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(
                prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            ).unsqueeze(0).to(device)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensors,
                    image_sizes=image_sizes,
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=10
                )

            output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

            pred_label = "Unknown"
            match = re.search(r'([A-H])', output_text) 
            
            if match:
                option_letter = match.group(1) 
                option_idx = ord(option_letter) - 65
                if 0 <= option_idx < len(EMOTION_LABELS):
                    pred_label = EMOTION_LABELS[option_idx]
            
            gt_label = str(row['Category']).strip()
            is_correct = pred_label.lower() == gt_label.lower()

            result_item = {
                "image_id": image_filename,
                "ground_truth": gt_label,
                "prediction": pred_label, 
                "pred_letter": match.group(1) if match else None,
                "raw_output": output_text, 
                "is_correct": is_correct
            }
            
            f_out.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            f_out.flush() 

    print("评估完成！")

if __name__ == "__main__":
    main()