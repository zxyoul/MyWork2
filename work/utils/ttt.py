import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from .vision import bbox_xyxy_to_patch_mask_xyxy
from .prompting import build_choice_token_ids, build_mcq_prompt
from .modeling import InteractionGuidedInjector, AffectiveReasoningLlava

def gather_label_logits(last_token_logits, label_token_ids):
    idx = torch.tensor(label_token_ids, device=last_token_logits.device, dtype=torch.long)
    return last_token_logits.index_select(dim=-1, index=idx)

def infer_grid_size(num_tokens: int):
    s = int(math.sqrt(num_tokens))
    if s * s == num_tokens:
        return s, s
    return None, None

def entropy_loss_from_probs(probs_fp32):
    logp = torch.log(probs_fp32.clamp_min(1e-9))
    ent = -(probs_fp32 * logp).sum(dim=-1)
    return ent.mean()

def cosine_alignment_loss(reasoning_tokens, subject_seed):
    avg = reasoning_tokens.mean(dim=1)  
    subj = subject_seed.squeeze(1)
    return -F.cosine_similarity(avg, subj, dim=-1).mean()

def run_fallback_inference(wrapper, input_embeds, choice_token_ids, label_names, attention_mask = None):
    # attention_mask 我先设置成 None
    device = wrapper.device
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = wrapper.llava(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            
        last_logits = out.logits[:, -1, :]
        label_logits = gather_label_logits(last_logits, choice_token_ids)
        probs = F.softmax(label_logits.float(), dim=-1)
        pred_idx = probs.argmax(dim=-1).item()
        
    pred_letter = chr(ord("A") + pred_idx)
    
    dummy_latents = torch.zeros(
        (1, wrapper.num_latents, wrapper.llava.config.hidden_size), 
        dtype=torch.bfloat16
    )
    
    return {
        "pred_idx": pred_idx,
        "pred_letter": pred_letter,
        "pred_label_name": label_names[pred_idx],
        "probs": probs.detach().cpu(),
        "latents": dummy_latents,
        "steps_used": 0,          
        "dtype_scene": "bfloat16",
    }

def RunAffectiveReasoning(
    wrapper: AffectiveReasoningLlava,
    injector: InteractionGuidedInjector,
    pixel_values,
    image_size_wh,
    label_names,
    bbox_xyxy=None,
    steps=10,
    lr=1e-3,
    lambda_align=0.1,
    lambda_ortho=0.2,
    entropy_stop=0.35,
    update_from_context_only=True,
    init_noise=0.05,
    debug_nan=True,
):
    wrapper.eval()
    injector.train()

    _, choice_token_ids = build_choice_token_ids(wrapper.tokenizer, len(label_names))
    # print(f"_: {_}")
    # print(f"choice_token_ids: {choice_token_ids}")

    user_prompt = build_mcq_prompt(label_names)
    # print(user_prompt)


    # print(f"pixel_values.shape: {pixel_values.shape}") # [1, 3, 384, 384]
    # print(f"image_size_wh: {image_size_wh}") # [1024, 683]

    new_input_embeds, new_attn_mask, (s, e) = wrapper.build_mm_inputs(
        pixel_values = pixel_values,
        image_size_wh = image_size_wh,
        user_prompt = user_prompt,
    )
    
    # print(f"new_input_embedding: {new_input_embeds}") 
    # print(f"new_attn_mask: {new_attn_mask}") # all true
    # print(f"s: {s}") # scene feature start and end
    # print(f"s: {e}")

    device = wrapper.device
    new_input_embeds = new_input_embeds.to(device=device)

    text_prefix = new_input_embeds[:, :s, :].to(dtype=torch.bfloat16) 
    scene_features = new_input_embeds[:, s:e, :].contiguous().to(dtype=torch.bfloat16)
    text_tail = new_input_embeds[:, e:, :].to(dtype=torch.bfloat16)

    # print(scene_features.shape) # [1, 729, 3854]

    B, N, D = scene_features.shape

    grid_h, grid_w = infer_grid_size(N) # 27 * 27
    subject_mask = None
    context_mask = None

    if bbox_xyxy is not None and grid_h is not None:
        subject_mask_1d = bbox_xyxy_to_patch_mask_xyxy(
            bbox_xyxy=bbox_xyxy,
            image_size_wh=image_size_wh,
            grid_h=grid_h,
            grid_w=grid_w,
            device=device,
        )

        subject_mask = subject_mask_1d.unsqueeze(0)    
        context_mask = (~subject_mask_1d).unsqueeze(0)      
        if context_mask.sum().item() < max(8, int(0.02 * N)) : # 东西太少就直接不进行
            context_mask = None            

    if context_mask is None or subject_mask is None :
        return run_fallback_inference(wrapper, new_input_embeds, choice_token_ids, label_names)

    
    # subj_tokens = scene_features[subject_mask.to(device=device)].unsqueeze(0) 
    # ctx_tokens = scene_features[context_mask.to(device=device)].unsqueeze(0)  

    # # 更新完之后的 context_mask
    # update_mask = context_mask if (update_from_context_only and context_mask is not None) else None

    # if update_mask is not None:
    #     update_mask = update_mask.to(device=device, dtype=torch.bool)

    # injector = injector.to(device=device, dtype=torch.bfloat16).eval()

    # seed = None

    # with torch.no_grad() :
    #     seed = ctx_tokens.mean(dim=1, keepdim=True)
    #     init_latents = seed.repeat(1, wrapper.num_latents, 1) # [1, K, D]
    #     init_latents = init_latents + torch.randn_like(init_latents, dtype=torch.bfloat16) * init_noise

    # latents = nn.Parameter(init_latents.clone().to(device=device, dtype=torch.bfloat16))

    # opt = optim.Adam([latents], lr=lr) 

    # ---------------------

    subj_tokens = scene_features[subject_mask.to(device=device)].unsqueeze(0) 
    ctx_tokens = scene_features[context_mask.to(device=device)].unsqueeze(0)  
    
    N_ctx = ctx_tokens.shape[1]
    num_latents = wrapper.num_latents

    with torch.no_grad():
        if N_ctx >= num_latents:
            rand_indices = torch.randperm(N_ctx, device=device)[:num_latents]
            init_latents = ctx_tokens[0, rand_indices, :].unsqueeze(0).clone() # [1, K, D]
        else:
            seed = ctx_tokens.mean(dim=1, keepdim=True) 
            init_latents = seed.repeat(1, num_latents, 1)

        init_latents = init_latents + torch.randn_like(init_latents, dtype=torch.bfloat16) * init_noise

    latents = nn.Parameter(init_latents.to(device=device, dtype=torch.bfloat16))

    optim_params = [{'params': latents, 'lr': lr}]
    if hasattr(injector, 'log_temperature'):
        injector.log_temperature.requires_grad_(True)
        optim_params.append({'params': injector.log_temperature, 'lr': lr * 10.0})

    opt = optim.Adam(optim_params)

    # ----------------------

    used_steps = 0

    for t in range(steps):
        used_steps = t + 1
        opt.zero_grad(set_to_none=True)

        reasoning_tokens, _, _ = injector(latents, ctx_tokens)

        full_embeds = torch.cat([text_prefix, subj_tokens, reasoning_tokens, text_tail], dim=1) 
        full_mask = torch.ones((1, full_embeds.shape[1]), device=device, dtype=torch.bool)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = wrapper.llava(
                inputs_embeds=full_embeds,
                attention_mask=full_mask,
                return_dict=True,
                use_cache=False,
            )

        last_logits = out.logits[:, -1, :]
        label_logits = gather_label_logits(last_logits, choice_token_ids)
        probs = F.softmax(label_logits.float(), dim=-1)

        # loss_conf = entropy_loss_from_probs(probs)
        # loss_reg = F.mse_loss(latents.float(), init_latents.float().detach()) 
        # loss = loss_conf + lambda_align * loss_reg

        # loss.backward()
        # torch.nn.utils.clip_grad_norm_([latents], max_norm=1.0)
        # opt.step()

        loss_conf = entropy_loss_from_probs(probs)
        delta = latents - init_latents.detach()
        loss_reg = torch.norm(delta, p=2, dim=-1).mean() 
        latents_2d = latents.squeeze(0) 
        norm_latents = F.normalize(latents_2d, p=2, dim=-1) 
        sim_matrix = torch.matmul(norm_latents, norm_latents.T) 
        eye = torch.eye(wrapper.num_latents, device=device, dtype=sim_matrix.dtype)
        loss_ortho = (sim_matrix * (~eye.bool())).abs().sum() / (wrapper.num_latents * (wrapper.num_latents - 1))
        loss = loss_conf + lambda_align * loss_reg + lambda_ortho * loss_ortho
        loss.backward()
        torch.nn.utils.clip_grad_norm_([latents], max_norm=1.0)
        opt.step()

        if loss_conf.item() < entropy_stop:
            break

    with torch.no_grad():
        final_reasoning_tokens, _, _ = injector(latents, ctx_tokens)
        full_embeds = torch.cat([text_prefix, subj_tokens, final_reasoning_tokens, text_tail], dim=1)
        full_mask = torch.ones((1, full_embeds.shape[1]), device=device, dtype=torch.bool)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16) :
            out = wrapper.llava(
                inputs_embeds=full_embeds,
                attention_mask=full_mask,
                return_dict=True,
                use_cache=False,
            )

        last_logits = out.logits[:, -1, :]
        label_logits = gather_label_logits(last_logits, choice_token_ids)
        probs = F.softmax(label_logits.float(), dim=-1)
        pred_idx = probs.argmax(dim=-1).item()

    pred_letter = chr(ord("A") + pred_idx)

    return {
        "pred_idx": pred_idx,
        "pred_letter": pred_letter,
        "pred_label_name": label_names[pred_idx],
        "probs": probs.detach().cpu(),
        "latents": latents.detach().cpu(),
        "steps_used": used_steps,
        "dtype_scene": "bfloat16",
    }