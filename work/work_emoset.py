import os
import torch
import copy
import warnings
import json
import re
from tqdm import tqdm
import torch.optim as optim
from PIL import Image

# ---

from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates

# ---

from utils.constants import EMOSET_EMOTION_LABELS, DEBUG_MODE
from utils.cli import parse_args
from utils.data import setup_data
from utils.vision import crop_and_draw, bbox_xyxy_to_patch_mask_xyxy, draw_red_bbox_on_image
from utils.prompting import build_choice_token_ids, build_mcq_prompt
from utils.modeling import InteractionGuidedInjector, AffectiveReasoningLlava
from utils.ttt import RunAffectiveReasoning

# ---

warnings.filterwarnings("ignore")

# ---

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ---

def check(option_logits_dict):
    # Pre = -1
    # Max = 0.0
    # keys = list(option_logits_dict.keys())
    # logits = torch.tensor([option_logits_dict[k] for k in keys], dtype=torch.float32)
    # probs = logits
    # vals, _ = torch.sort(probs, descending=True)
    # for value in vals :
    #     val = float(value) 
    #     if Pre == -1 :
    #         Pre = val
    #         continue
    #     Max = max(Max, Pre - val)
    #     Pre = val

    # return Max

    keys = list(option_logits_dict.keys())
    logits = torch.tensor([option_logits_dict[k] for k in keys], dtype=torch.float32)
    probs = logits
    vals, _ = torch.sort(probs, descending=True)

    return vals[0] - vals[1]

# ---

def try_enable_gradient_checkpointing(model):
    enabled = False
    try:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            enabled = True
        if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable()
            enabled = True
    except Exception:
        enabled = False
    return enabled

# ---

def main():
    args = parse_args()
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    with open(args.test_json, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    bboxes_dict = {}
    if args.bboxes_json and os.path.exists(args.bboxes_json):
        with open(args.bboxes_json, 'r', encoding='utf-8') as f:
            bboxes_dict = json.load(f)

    print(f"Loading Model: {args.model_path}")
    
    device = "cuda"
    device_map = "auto"
    llava_model_args = {"multimodal": True}
    
    overwrite_config = {}
    overwrite_config["image_aspect_ratio"] = "pad"
    overwrite_config["mm_vision_tower"] = args.vision_tower_path
    llava_model_args["overwrite_config"] = overwrite_config

    tokenizer, model, image_processor, max_length = load_pretrained_model(
        args.model_path, None, args.model_name, 
        device_map=device_map, 
        **llava_model_args
    )
    model.eval()
    
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    ckpt_on = try_enable_gradient_checkpointing(model)
    print("Gradient checkpointing:", ckpt_on)

    wrapper = AffectiveReasoningLlava(
        model, tokenizer, 
        conv_template=args.conv_template, 
        num_latents=args.num_latents
    ).eval()

    injector = InteractionGuidedInjector(
        dim=model.config.hidden_size, 
        top_k=10
    ).to(
        device=next(model.parameters()).device,
        dtype=torch.bfloat16
    )

    # 准备 Token ID
    target_options = ["A", "B", "C", "D", "E", "F", "G", "H"]
    target_token_ids = {}
    for opt in target_options:
        ids = tokenizer.encode(opt, add_special_tokens=False)
        if len(ids) > 0: target_token_ids[opt] = ids[0]
    
    options_str = "\n".join([f"{chr(65+i)}. {label}" for i, label in enumerate(EMOSET_EMOTION_LABELS)])

    # 统计变量
    all_correct = 0
    valid_samples = 0
    print(f"Results will be saved to: {args.output_file}")
    
    # 清空文件
    open(args.output_file, 'w').close()

    cnt = 0 

    with open(args.output_file, 'w', encoding='utf-8') as f_out:        
        for item in tqdm(test_data):
            cnt = cnt + 1
            if cnt == 2 and DEBUG_MODE :
                break

            rel_img_path = item[1]
            image_path = os.path.join(args.EMOSET_dataset_root, rel_img_path)

            try:
                box = bboxes_dict[rel_img_path]
            except ValueError: continue

            if box is None : 
                raw_image = Image.open(image_path).convert('RGB')
                img_input = raw_image.copy()
                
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
                
                gt_label_name = item[0].strip().lower()
                is_correct = (pred_label.lower() == gt_label_name)
                if is_correct: 
                    all_correct += 1
                valid_samples += 1
                f_out.write(json.dumps({
                    "ground_truth": gt_label_name, 
                    "prediction": pred_label, 
                    "is_correct": is_correct
                }) + "\n")
                continue

            img_global, img_local = crop_and_draw(image_path, box)
            if img_global is None: continue 
            images = [img_local] 
            image_sizes = [img.size for img in images]
            image_tensors = process_images(images, image_processor, model.config)
            image_tensors = [_image.to(dtype=torch.float16, device=device) for _image in image_tensors]

            # --- Fast Path ---

            qs = (
                f"{DEFAULT_IMAGE_TOKEN}\nBased on the visual content and overall context, "
                f"what is the primary emotion conveyed in this image?\nSelect from:\n{options_str}\n"
                "Answer with the option letter.\nThe answer is:"
            )

            conv = copy.deepcopy(conv_templates[args.conv_template]) 
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids, images=image_tensors, image_sizes=image_sizes,
                    do_sample=False, temperature=0, max_new_tokens=10,   
                    return_dict_in_generate=True, output_scores=True           
                )
                output_ids = outputs.sequences
                output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

                all_option_scores = {}    
                prediction_confidence = 0.0 
                entropy = 10.0           
                
                try:
                    if outputs.scores:
                        probs = torch.softmax(outputs.scores[0][0], dim=-1)
                        entropy = -torch.sum(probs * torch.log(probs + 1e-9)).item()
                        for opt, tid in target_token_ids.items():
                            all_option_scores[opt] = round(probs[tid].item(), 6)
                        
                        gen_idx = input_ids.shape[1] if output_ids.shape[1] > input_ids.shape[1] else 0
                        actual_token_id = output_ids[0, gen_idx].item()
                        prediction_confidence = probs[actual_token_id].item()
                except Exception: pass

            pred_label = "Unknown"
            pred_letter = None
            match = re.search(r'([A-H])', output_text)
            if match:
                pred_letter = match.group(1) 
                option_idx = ord(pred_letter) - 65
                if 0 <= option_idx < len(EMOSET_EMOTION_LABELS): pred_label = EMOSET_EMOTION_LABELS[option_idx]
            
            final_pred_label = pred_label
            final_strategy = "Direct"
            gap = check(all_option_scores)
            FLAG = True
            
            if gap > args.confidence_threshold:
                FLAG = False 
            # ——————————-----------------------
            # bbox_xyxy_raw = (float(row['xmin']), float(row['ymin']), float(row['xmax']), float(row['ymax']))
            # img_raw = Image.open(image_path).convert("RGB")
            # img_global_with_box = draw_red_bbox_on_image(img_raw, bbox_xyxy_raw, width=6)
            # global_image_tensors = process_images([img_global_with_box], image_processor, model.config)
            # global_image_tensors = [_image.to(dtype=torch.float16, device=device) for _image in global_image_tensors]
            # global_image_sizes = [img_global_with_box.size]

            # qs_global = (
            #     f"{DEFAULT_IMAGE_TOKEN}\n"
            #     "The person of interest is the one inside the RED bounding box in the image.\n"
            #     "Considering both the target person's facial expression/body language and their interaction with the surrounding environment, what is their emotion?\n"
            #     f"Select the best option from the following:\n{options_str}\n"
            #     "Answer with the option letter.\n"
            #     "The answer is:"
            # )

            # conv_global = copy.deepcopy(conv_templates[args.conv_template])
            # conv_global.append_message(conv_global.roles[0], qs_global)
            # conv_global.append_message(conv_global.roles[1], None)
            # prompt_global = conv_global.get_prompt()
            # input_ids_global = tokenizer_image_token(prompt_global, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

            # with torch.inference_mode():
            #     global_outputs = model.generate(
            #         input_ids_global,
            #         images=global_image_tensors, 
            #         image_sizes=global_image_sizes,
            #         do_sample=False, 
            #         temperature=0, 
            #         max_new_tokens=10,
            #         return_dict_in_generate=True
            #     )
            #     global_output_text = tokenizer.batch_decode(global_outputs.sequences, skip_special_tokens=True)[0].strip()
            #     global_match = re.search(r'([A-H])', global_output_text)
            #     global_pred_letter = global_match.group(1) if global_match else None

            # if global_pred_letter is None or global_pred_letter != pred_letter:
            #     FLAG = True
            # ————————————---------------------------------

            # --- TTT Path ---
            gt_label = item[0].strip().lower()
            
            if FLAG:
                bbox_xyxy = bboxes_dict[rel_img_path]
                img = Image.open(image_path).convert("RGB")
                img_box = draw_red_bbox_on_image(img, bbox_xyxy, width=6)
                pixel_values = process_images([img_box], image_processor, model.config)

                result = RunAffectiveReasoning(
                    wrapper=wrapper,
                    injector=injector,
                    pixel_values=pixel_values,
                    image_size_wh=img.size,
                    label_names=EMOSET_EMOTION_LABELS,
                    bbox_xyxy=bbox_xyxy,

                    steps=args.ttt_steps,
                    lr=args.ttt_lr,
                    lambda_align=args.lambda_align,
                    lambda_ortho=args.lambda_ortho,
                    entropy_stop=args.entropy_stop,
                    init_noise=args.init_noise,
                    

                    update_from_context_only=True,
                    debug_nan=False,
                )
                final_pred_label = result["pred_label_name"]
                pred_letter = result["pred_letter"]
                final_strategy = "TTT"

            is_correct = final_pred_label.lower() == gt_label.lower()
            if is_correct: all_correct += 1
            valid_samples += 1

            result_item = {
                "ground_truth": gt_label, 
                "prediction": final_pred_label, 
                "is_correct": is_correct              
            }

            f_out.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            f_out.flush() 

    print(f"\n✅ 测试完成！ Baseline Accuracy: {all_correct}/{valid_samples} = {all_correct/valid_samples:.4f}")

if __name__ == "__main__":
    main()