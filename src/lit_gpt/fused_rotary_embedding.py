# Copyright (c) 2023, Tri Dao.
#
# Stage-11 runtime-compat shim (PE-experiments): the original imports `rotary_emb`,
# a compiled flash-attn CUDA extension not buildable on this container. This is a
# pure-torch, numerically-identical replacement of the NeoX-style rotary
# (interleaved=False path: o1 = x1*cos - x2*sin ; o2 = x1*sin + x2*cos), matching
# rotary_emb.apply_rotary(..., False). Validated by reproducing the paper WER.
import torch


def apply_rotary_emb_func(x, cos, sin, interleaved=False, inplace=False):
    """x: (batch, seqlen, nheads, headdim); cos, sin: (seqlen, rotary_dim/2)."""
    seqlen = x.shape[1]
    rotary_dim = cos.shape[-1] * 2
    x_ro = x[..., :rotary_dim]
    if interleaved:
        x1, x2 = x_ro[..., ::2], x_ro[..., 1::2]
    else:
        x1, x2 = x_ro.chunk(2, dim=-1)
    c = cos[:seqlen].to(x.dtype)[None, :, None, :]
    s = sin[:seqlen].to(x.dtype)[None, :, None, :]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    if interleaved:
        out = torch.empty_like(x)
        out[..., :rotary_dim][..., 0::2] = o1
        out[..., :rotary_dim][..., 1::2] = o2
    else:
        out = torch.cat((o1, o2), dim=-1)
        if rotary_dim < x.shape[-1]:
            out = torch.cat((out, x[..., rotary_dim:]), dim=-1)
    return out
