import os
import torch
import copy
import warnings
import json
from PIL import Image, ImageDraw
from tqdm import tqdm

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

from utils.constants import EMOSET_EMOTION_LABELS
from utils.cli import parse_args

warnings.filterwarnings("ignore")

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

def draw_red_bbox(image, bbox, width=5):
    draw = ImageDraw.Draw(image)
    draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline="red", width=width)
    return image

def get_crop_subject(image, bbox):
    if bbox is None:
        return image.copy()
    try:
        xmin, ymin, xmax, ymax = bbox
        w, h = image.size
        xmin = max(0, int(xmin))
        ymin = max(0, int(ymin))
        xmax = min(w, int(xmax))
        ymax = min(h, int(ymax))
        if xmin >= xmax or ymin >= ymax:
            return image.copy()
        cropped_img = image.crop((xmin, ymin, xmax, ymax))
        return cropped_img
    except Exception as e:
        print(f"⚠️ 裁剪时出错，返回原图: {e}")
        return image.copy()



def main():
    args = parse_args()
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    print(f"📖 正在加载测试数据: {args.test_json}")
    with open(args.test_json, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    bboxes_dict = {}
    if args.bboxes_json and os.path.exists(args.bboxes_json):
        print(f"📦 正在加载边界框数据: {args.bboxes_json}")
        with open(args.bboxes_json, 'r', encoding='utf-8') as f:
            bboxes_dict = json.load(f)

    print("⏳ 正在加载 LLaVA 模型...")
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, args.model_name, device_map="auto",
        overwrite_config={"mm_vision_tower": args.vision_tower_path}
    )
    model.eval()

    choice_token_ids = build_choice_token_ids(tokenizer, len(EMOSET_EMOTION_LABELS))
    options_str = "\n".join([f"{chr(65+i)}. {label}" for i, label in enumerate(EMOSET_EMOTION_LABELS)])
    
    qs = (f"{DEFAULT_IMAGE_TOKEN}\nBased on the visual content, "
          f"what is the primary emotion conveyed in this image?\nSelect from:\n{options_str}\n"
          "Answer with the option letter.\nThe answer is:")

    all_correct = 0
    valid_samples = 0
    
    print(f"🚀 开始测试，结果将保存至: {args.output_file}")
    with open(args.output_file, 'w', encoding='utf-8') as f_out:
        
        for item in tqdm(test_data):
            # EMOSET test.json 的格式: ["emotion", "image/...jpg", "annotation/...json"]
            gt_label_name = item[0].strip().lower()
            rel_img_path = item[1]
            image_path = os.path.join(args.EMOSET_dataset_root, rel_img_path)
            
            try:
                raw_image = Image.open(image_path).convert('RGB')
                img_input = raw_image.copy()
                bbox = bboxes_dict[rel_img_path]
                img_input = get_crop_subject(img_input, bbox)
                image_tensors = process_images([img_input], image_processor, model.config)
                image_tensors = [_i.to(dtype=torch.float16, device="cuda") for _i in image_tensors]
                conv = copy.deepcopy(conv_templates[args.conv_template])
                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                input_ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
                with torch.inference_mode():
                    outputs = model.generate(
                        input_ids, 
                        images=image_tensors, 
                        image_sizes=[img_input.size], 
                        do_sample=False, 
                        temperature=0, 
                        max_new_tokens=1, 
                        output_scores=True, 
                        return_dict_in_generate=True
                    )
                
                first_token_logits = outputs.scores[0][0] 
                label_logits = first_token_logits[choice_token_ids]
                pred_index = torch.argmax(label_logits).item() # 0, 1, 2...
                pred_label = EMOSET_EMOTION_LABELS[pred_index]
                
                conf = torch.softmax(label_logits.float(), dim=-1).max().item()

                is_correct = (pred_label.lower() == gt_label_name)

                if is_correct: 
                    all_correct += 1
                valid_samples += 1

                f_out.write(json.dumps({
                    "image_id": rel_img_path, 
                    "ground_truth": gt_label_name, 
                    "prediction": pred_label, 
                    "confidence": round(conf, 4), 
                    "is_correct": is_correct
                }) + "\n")

            except Exception as e:
                print(f"⚠️ 处理图片 {rel_img_path} 时出错: {e}")

    if valid_samples > 0:
        print(f"\n✅ 测试完成！ Baseline Accuracy: {all_correct}/{valid_samples} = {all_correct/valid_samples:.4f}")
    else:
        print("\n❌ 没有成功处理任何样本。")

if __name__ == "__main__":
    main()