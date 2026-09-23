"""Stage-11 compat: pure-torch drop-in for xformers.ops.SwiGLU (non-packed), with the
SAME parameter names (w1, w2, w3) so pretrained SwiGLU weights load unchanged.
xformers SwiGLU(non-packed): y = w3( silu(w1(x)) * w2(x) ). Validated by WER reproduction.
"""
import torch
from torch import nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        out_features=None,
        bias=True,
        *,
        _pack_weights=True,
    ):
        super().__init__()
        out_features = out_features if out_features is not None else in_features
        # Non-packed layout (matches the _pack_weights=False call in LLaMAMLP).
        self.w1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.w2 = nn.Linear(in_features, hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
