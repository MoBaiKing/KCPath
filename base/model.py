"""Qwen2.5-VL-3B with language-side LoRA and an MLP for KCPath score fusion."""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoProcessor, Qwen2_5_VLModel

from rtc.data import render_white


class Encoder:
    """把一道题编码成 Qwen 对话序列：<图像块>×k + 题干（超长时按头尾保留），与 Qwen 原生模板一致。"""

    def __init__(self, cfg):
        self.processor = AutoProcessor.from_pretrained(
            cfg["model_path"],
            local_files_only=True,
            use_fast=False,
            min_pixels=cfg["min_pixels"],
            max_pixels=cfg["max_pixels"],
        )
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "right"
        self.merge = int(self.processor.image_processor.merge_size)
        self.max_images = cfg["max_images"]
        marker = "__QUESTION_CONTENT__"
        template = self.tok.apply_chat_template(
            [{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True
        )
        prefix, suffix = template.split(marker)
        self.prefix = self.tok.encode(prefix, add_special_tokens=False)
        self.suffix = self.tok.encode(suffix, add_special_tokens=False)
        self.budget = cfg["text_tokens"] - len(self.prefix) - len(self.suffix)
        ids = self.tok.convert_tokens_to_ids(["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
        self.v_start, self.v_pad, self.v_end = ids

    def image_slots(self, row, epoch, training):
        paths = row["image_paths"]
        if not paths:
            return []
        count = min(self.max_images, len(paths))
        offset = (epoch * count) % len(paths) if training else 0  # 训练时按轮次轮换图片
        return [paths[(offset + i) % len(paths)] for i in range(count)]

    def __call__(self, rows, epoch=0, training=False):
        content = self.tok([str(r["text"]) for r in rows], add_special_tokens=False)["input_ids"]
        sequences, images = [], []
        for row, ids in zip(rows, content):
            if len(ids) > self.budget:
                head = (self.budget + 1) // 2
                ids = ids[:head] + ids[len(ids) - (self.budget - head) :]
            paths = self.image_slots(row, epoch, training)
            images += [render_white(path) for path in paths]
            sequences.append((ids, len(paths)))
        pixel_values = grid = None
        if images:
            out = self.processor.image_processor(images=images, return_tensors="pt")
            pixel_values, grid = out["pixel_values"], out["image_grid_thw"]
        built, k = [], 0
        for ids, n in sequences:
            block = []
            for _ in range(n):
                tokens = int(grid[k].prod()) // (self.merge**2)
                block += [self.v_start] + [self.v_pad] * tokens + [self.v_end]
                k += 1
            built.append(self.prefix + block + ids + self.suffix)
        batch = self.tok.pad(
            {"input_ids": built}, padding=True, return_attention_mask=True, return_tensors="pt"
        )
        result = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        if images:
            result.update(pixel_values=pixel_values, image_grid_thw=grid)
        return result


class QwenVLMLP(nn.Module):
    def __init__(self, cfg, n_classes):
        super().__init__()
        base = Qwen2_5_VLModel.from_pretrained(
            cfg["model_path"], local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        base.config.use_cache = False
        base.visual.requires_grad_(False)
        self.model = get_peft_model(
            base,
            LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
            ),
        )
        # 原生视觉塔不在 LoRA 目标内；再次显式冻结，防止 target_modules 命中视觉注意力的同名层。
        for name, p in self.model.named_parameters():
            if ".visual." in name:
                p.requires_grad_(False)
        if cfg["gradient_checkpointing"]:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        hidden = int(base.config.text_config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden, cfg["mlp_hidden"]),
            nn.GELU(),
            nn.Dropout(cfg["mlp_dropout"]),
            nn.Linear(cfg["mlp_hidden"], n_classes),
        )

    @property
    def visual(self):
        return self.model.get_base_model().visual

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def forward(self, batch):
        out = self.model(**batch, use_cache=False, return_dict=True).last_hidden_state
        mask = batch["attention_mask"]
        last = (
            torch.arange(mask.shape[1], device=mask.device)[None]
            .expand_as(mask)
            .masked_fill(~mask.bool(), -1)
            .max(1)
            .values
        )
        pooled = out[torch.arange(out.shape[0], device=out.device), last].float()
        with torch.autocast("cuda", enabled=False):
            return self.head(pooled)

    def trainables(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}

    def restore(self, state):
        current = dict(self.named_parameters())
        if set(state) != {n for n, p in current.items() if p.requires_grad}:
            raise ValueError("可训练参数集合变化")
        with torch.no_grad():
            for n, v in state.items():
                current[n].copy_(v.to(current[n].device, current[n].dtype))
