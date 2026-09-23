"""Minimal zero-init LoRA for Whisfusion's TransEncoder (Stage-11). Wraps target nn.Linear
layers; B is zero-init so BA=0 at start -> the injected model is bit-identical to baseline
(WER preserved by construction, sidestepping the full-FT fragility of Finding 1). Only lora_A/
lora_B train; the base weight stays frozen."""
from __future__ import annotations
import math
import torch
import torch.nn as nn

TARGETS = ("attn.attn", "attn.proj", "cross_attn.q_proj", "cross_attn.kv_proj", "cross_attn.proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # A random, B=0 -> delta=0 at init

    def forward(self, x):
        out = self.base(x)
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * delta


def inject_lora(model, r=16, alpha=32, targets=TARGETS):
    """Replace target Linears in every decoder block with LoRALinear. Returns list of LoRA params."""
    for blk in model.transformer.h:
        if "attn.attn" in targets:
            blk.attn.attn = LoRALinear(blk.attn.attn, r, alpha)
        if "attn.proj" in targets:
            blk.attn.proj = LoRALinear(blk.attn.proj, r, alpha)
        if "cross_attn.q_proj" in targets:
            blk.cross_attn.q_proj = LoRALinear(blk.cross_attn.q_proj, r, alpha)
        if "cross_attn.kv_proj" in targets:
            blk.cross_attn.kv_proj = LoRALinear(blk.cross_attn.kv_proj, r, alpha)
        if "cross_attn.proj" in targets:
            blk.cross_attn.proj = LoRALinear(blk.cross_attn.proj, r, alpha)
    lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
    return lora_params


def lora_state_dict(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state(model, sd):
    own = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in sd.items():
            if n in own:
                own[n].copy_(v.to(own[n].device))
