import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # .../LLaVA-NeXT
sys.path.insert(0, str(ROOT))

from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, IGNORE_INDEX

class InteractionGuidedInjector(nn.Module):
    def __init__(self, dim: int, top_k: int = 10):
        super().__init__()
        self.dim = dim
        self.top_k = top_k
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, latents, scene_features, interaction_mask=None):
        device = latents.device
        dtype = latents.dtype
                
        attn_scores = torch.bmm(latents, scene_features.transpose(1, 2))
        temperature = torch.exp(self.log_temperature).clamp(min=0.01, max=10.0)
        attn_scores = attn_scores / (math.sqrt(self.dim) * temperature)

        if interaction_mask is not None:
            m = interaction_mask.unsqueeze(1).to(dtype=torch.bool)
            attn_scores = attn_scores.masked_fill(~m, float('-inf'))

        if attn_scores.size(-1) > self.top_k:
            kth_values, _ = attn_scores.topk(self.top_k, dim=-1)
            kth_thresholds = kth_values[:, :, -1:] 
            attn_scores = torch.where(
                attn_scores >= kth_thresholds, 
                attn_scores, 
                torch.tensor(float('-inf'), device=device, dtype=dtype)
            )

        w = F.softmax(attn_scores.float(), dim=-1).to(dtype)
        ctx = torch.bmm(w, scene_features)
        reasoning = torch.cat([latents, ctx], dim=1) 
        reasoning = torch.nan_to_num(reasoning, nan=0.0, posinf=1e4, neginf=-1e4)

        return reasoning, ctx, w

class AffectiveReasoningLlava(nn.Module):
    def __init__(self, original_llava_model, tokenizer, conv_template="qwen_1_5", num_latents=4):
        super().__init__()
        self.llava = original_llava_model
        self.tokenizer = tokenizer
        self.conv_template = conv_template
        self.num_latents = num_latents

        for p in self.llava.parameters():
            p.requires_grad = False

        if hasattr(self.llava.config, "use_cache"):
            self.llava.config.use_cache = False

    @property
    def device(self):
        return next(self.llava.parameters()).device

    @torch.no_grad()
    def build_mm_inputs(self, pixel_values, image_size_wh, user_prompt: str):
        if isinstance(pixel_values, list):
            assert len(pixel_values) == 1
            pixel_values = pixel_values[0]

        device = self.device
        vt = self.llava.get_vision_tower()
        vt_param = next(vt.parameters())
        pixel_values = pixel_values.to(device=vt_param.device, dtype=vt_param.dtype)

        conv = copy.deepcopy(conv_templates[self.conv_template])
        conv.append_message(conv.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{user_prompt}")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)

        attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        labels = input_ids.clone()

        outputs = self.llava.prepare_inputs_labels_for_multimodal(
            input_ids=input_ids,
            position_ids=None,
            attention_mask=attention_mask,
            past_key_values=None,
            labels=labels,
            images=pixel_values,
            modalities=["image"],
            image_sizes=[image_size_wh],
        )

        _, _, _, new_attention_mask, new_input_embeds, new_labels = outputs

        # new_labels 是这个模型的标记，把 -100 替换为图像的 Token

        if new_attention_mask is None:
            T = new_input_embeds.shape[1]
            new_attention_mask = torch.ones((1, T), device=new_input_embeds.device, dtype=torch.bool)

        labels_1d = new_labels[0]
        idx = torch.where(labels_1d == IGNORE_INDEX)[0]
        if idx.numel() == 0:
            raise RuntimeError("Cannot find image span. Check <image> token.")

        start = idx.min().item()
        end = idx.max().item() + 1
        return new_input_embeds, new_attention_mask, (start, end)
