import os
import torch
import copy
import warnings
import pandas as pd
import json
import argparse
import re
from PIL import Image
from tqdm import tqdm

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

warnings.filterwarnings("ignore")

EMOTION_LABELS = ["Surprise", "Happiness", "Sadness", "Anger", "Fear", "Disgust", "Excitement", "Peace"]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="/data/xiyan.zhao/work/dataset/HECO/HECO_Labels_with_split.csv")
    parser.add_argument("--image_root", type=str, default="/data/xiyan.zhao/work/dataset/HECO/Data")
    parser.add_argument("--model_path", type=str, default="/data/xiyan.zhao/work/model/llava-onevision")
    parser.add_argument("--vision_tower_path", type=str, default="/data/xiyan.zhao/work/model/siglip-so400m-patch14-384/")
    parser.add_argument("--output_file", type=str, default="result/baseline_heco.jsonl")
    parser.add_argument("--model_name", type=str, default="llava_qwen")
    parser.add_argument("--conv_template", type=str, default="qwen_1_5")
    return parser.parse_args()

def build_choice_token_ids(tokenizer, num_classes: int):
    letters = [chr(ord("A") + i) for i in range(num_classes)]
    candidates = [f" {ch}" for ch in letters]
    token_ids = []
    ok = True
    for s in candidates:
        ids = tokenizer(s, add_special_tokens=False).input_ids
        if len(ids) != 1:
            ok = False; break
        token_ids.append(ids[0])
    if ok: return token_ids
    
    token_ids = []
    for ch in letters:
        ids = tokenizer(ch, add_special_tokens=False).input_ids
        token_ids.append(ids[0])
    return token_ids

from PIL import ImageDraw

def draw_red_bbox(image, bbox, width=5):
    draw = ImageDraw.Draw(image)
    draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline="red", width=width)
    return image

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    df_test = pd.read_csv(args.csv_path)
    df_test = df_test[df_test['split'] == 'test'].reset_index(drop=True)

    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, args.model_name, device_map="auto",
        overwrite_config={"mm_vision_tower": args.vision_tower_path}
    )
    model.eval()

    choice_token_ids = build_choice_token_ids(tokenizer, len(EMOTION_LABELS))
    options_str = "\n".join([f"{chr(65+i)}. {label}" for i, label in enumerate(EMOTION_LABELS)])
    
    all_correct = 0
    with open(args.output_file, 'w', encoding='utf-8') as f_out:
        for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
            image_path = os.path.join(args.image_root, row['Image'])
            try:
                raw_image = Image.open(image_path).convert('RGB')
                w, h = raw_image.size
                
                xmin, ymin, xmax, ymax = float(row['xmin']), float(row['ymin']), float(row['xmax']), float(row['ymax'])
                if xmax <= 1.0 and ymax <= 1.0:
                    xmin, xmax, ymin, ymax = xmin * w, xmax * w, ymin * h, ymax * h
                
                bbox = [int(xmin), int(ymin), int(xmax), int(ymax)]
                img_with_box = draw_red_bbox(raw_image.copy(), bbox, width=6)
                
                image_tensors = process_images([img_with_box], image_processor, model.config)
                image_tensors = [_i.to(dtype=torch.float16, device="cuda") for _i in image_tensors]

                qs = (f"{DEFAULT_IMAGE_TOKEN}\nBased on the facial expression and body language, "
                      f"what is the emotion of the target person?\nSelect from:\n{options_str}\n"
                      "Answer with the option letter.\nThe answer is:")

                conv = copy.deepcopy(conv_templates[args.conv_template])
                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                input_ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()


                with torch.inference_mode():
                    outputs = model.generate(
                        input_ids, 
                        images=image_tensors, 
                        image_sizes=[img_with_box.size], 
                        do_sample=False, 
                        temperature=0, 
                        max_new_tokens=1, 
                        output_scores=True, 
                        return_dict_in_generate=True
                    )
                
                first_token_logits = outputs.scores[0][0] 
                label_logits = first_token_logits[choice_token_ids]
                pred_index = torch.argmax(label_logits).item() # 0, 1, 2...
                pred_label = EMOTION_LABELS[pred_index]
                pred_letter = chr(65 + pred_index)
                
                conf = torch.softmax(label_logits.float(), dim=-1).max().item()

                try:
                    gt_index = int(row['Category'])
                    gt_label_name = EMOTION_LABELS[gt_index].lower()
                except ValueError:
                    gt_label_name = str(row['Category']).strip().lower()

                is_correct = pred_label.lower() == gt_label_name

                if is_correct: 
                    all_correct += 1

                f_out.write(json.dumps({
                    "image_id": row['Image'], "ground_truth": gt_label_name, 
                    "prediction": pred_label, "confidence": round(conf, 4), "is_correct": is_correct
                }) + "\n")

            except Exception as e:
                print(f"Error processing {row['Image']}: {e}")

    print(f"Baseline Accuracy: {all_correct}/{len(df_test)} = {all_correct/len(df_test):.4f}")

if __name__ == "__main__":
    main()