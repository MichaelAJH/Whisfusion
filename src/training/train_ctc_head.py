"""Stage-11 acoustic-cardinality: train a CTC head on FROZEN Whisper encoder features
(1500x768) -> TinyLlama token space. CTC gives a monotonic frame->token alignment, so it is
good at CARDINALITY (how many subwords the acoustics support) -- exactly what the parallel
diffusion decode gets wrong. At inference we align the diffusion hypothesis to the CTC
hypothesis to decide edit PLACEMENT (Finding 4's remaining wall), then let the LoRA filler fill.
Trains from cached .pt {hidden_states:[1500,768], transcript}. No diffusion model needed here."""
from __future__ import annotations
import argparse, math, time
from pathlib import Path
import torch, torch.nn as nn
from transformers import AutoTokenizer

VOCAB = 32000          # TinyLlama
BLANK = VOCAB          # extra blank class
TOKNAME = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"


class CTCHead(nn.Module):
    def __init__(self, d=768, hidden=1024, vocab=VOCAB):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, vocab + 1))

    def forward(self, x):  # (T, d) -> (T, vocab+1)
        return self.net(x)


class TransformerCTCHead(nn.Module):
    """Deeper CTC head: a few self-attention layers over the frozen Whisper features so the
    head can use temporal context to resolve subword segmentation/cardinality. Sinusoidal
    positional encoding is essential -- without it CTC collapses to all-blank."""
    def __init__(self, d=768, hidden=512, vocab=VOCAB, layers=4, nhead=8, maxlen=1500):
        super().__init__()
        self.proj = nn.Linear(d, hidden)
        pe = torch.zeros(maxlen, hidden)
        pos = torch.arange(maxlen).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, hidden, 2).float() * (-math.log(10000.0) / hidden))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        enc = nn.TransformerEncoderLayer(hidden, nhead, dim_feedforward=hidden * 4,
                                         batch_first=True, activation="gelu", dropout=0.1)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, vocab + 1)

    def forward(self, x):  # (T, d) -> (T, vocab+1)
        T = x.shape[0]
        h = self.proj(x) + self.pe[:T]
        h = self.enc(h.unsqueeze(0))[0]
        return self.out(self.norm(h))


class ConvCTCHead(nn.Module):
    """Conv CTC head (Wav2Letter/QuartzNet-style): stacked 1D convolutions give local temporal
    context while staying frame-rate-preserving and CTC-friendly -- trains far more reliably than
    attention from scratch on limited data."""
    def __init__(self, d=768, hidden=640, vocab=VOCAB, layers=6, k=5):
        super().__init__()
        self.inp = nn.Conv1d(d, hidden, 1)
        blocks = []
        for _ in range(layers):
            blocks.append(nn.Sequential(
                nn.Conv1d(hidden, hidden, k, padding=k // 2, groups=1),
                nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(0.1)))
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Conv1d(hidden, vocab + 1, 1)

    def forward(self, x):  # (T, d) -> (T, vocab+1)
        h = self.inp(x.transpose(0, 1).unsqueeze(0))  # (1, hidden, T)
        for b in self.blocks:
            h = h + b(h)                               # residual
        return self.out(h).squeeze(0).transpose(0, 1)  # (T, vocab+1)


def make_head(arch, hidden):
    if arch == "transformer":
        return TransformerCTCHead(hidden=hidden)
    if arch == "conv":
        return ConvCTCHead(hidden=hidden)
    return CTCHead(hidden=hidden)


@torch.no_grad()
def ctc_greedy(logits):
    """Greedy CTC decode: argmax per frame, collapse repeats, drop blank. Returns token ids."""
    ids = logits.argmax(-1).tolist()
    out = []; prev = None
    for t in ids:
        if t != prev and t != BLANK:
            out.append(t)
        prev = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--val_dir", default=None)
    ap.add_argument("--out", default="/tmp/wf_data/ctc_head.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--arch", type=str, default="mlp", choices=["mlp", "transformer", "conv"])
    ap.add_argument("--max_files", type=int, default=100000)
    ap.add_argument("--log_every", type=int, default=400)
    ap.add_argument("--mirror", default=None, help="also save each epoch ckpt to this durable path (e.g. /home)")
    a = ap.parse_args()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(TOKNAME)
    head = make_head(a.arch, a.hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    files = sorted(Path(a.train_dir).rglob("*.pt"))[:a.max_files]
    total_steps = max(1, len(files) * a.epochs); warmup = int(0.05 * total_steps)
    print(f"CTC train on {len(files)} files x{a.epochs} ep, arch {a.arch}, hidden {a.hidden}, lr {a.lr}, warmup {warmup}", flush=True)
    step = 0; t0 = time.time()
    for ep in range(a.epochs):
        run = rn = 0.0
        for fp in files:
            try:
                rec = torch.load(fp, map_location="cpu", weights_only=False)
                feats = rec["hidden_states"].to(dev).float()  # (1500,768)
                gt = rec["transcript"]
            except Exception:
                continue
            tgt = tok.encode(gt, add_special_tokens=False)
            if not tgt or len(tgt) >= feats.shape[0]:
                continue
            logits = head(feats)                                   # (T, C)
            logp = logits.log_softmax(-1).unsqueeze(1)             # (T,1,C)
            tt = torch.tensor(tgt, device=dev)
            il = torch.tensor([feats.shape[0]], device=dev)
            tl = torch.tensor([len(tgt)], device=dev)
            loss = ctc(logp, tt, il, tl)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            lr_scale = min(1.0, (step + 1) / max(1, warmup))
            for g in opt.param_groups:
                g["lr"] = a.lr * lr_scale
            opt.step()
            run += loss.item(); rn += 1; step += 1
            if step % a.log_every == 0:
                print(f"ep{ep} step{step} ctc_loss={run/rn:.3f} ({rn:.0f}ex {time.time()-t0:.0f}s)", flush=True)
                run = rn = 0.0
        ckpt = {"state_dict": head.state_dict(), "hidden": a.hidden, "arch": a.arch,
                "vocab": VOCAB, "blank": BLANK}
        torch.save(ckpt, a.out)
        if a.mirror:
            import shutil
            Path(a.mirror).parent.mkdir(parents=True, exist_ok=True)
            try:
                torch.save(ckpt, a.mirror)
            except Exception as e:
                print(f"  [mirror failed: {e}]", flush=True)
        # quick val WER
        if a.val_dir:
            import jiwer, re
            def norm(t): return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())
            vfiles = sorted(Path(a.val_dir).rglob("*.pt"))[:60]
            wers = []
            head.eval()
            with torch.no_grad():
                for vf in vfiles:
                    rec = torch.load(vf, map_location="cpu", weights_only=False)
                    feats = rec["hidden_states"].to(dev).float()
                    hyp = tok.decode(ctc_greedy(head(feats)), skip_special_tokens=True)
                    wers.append(jiwer.wer(norm(rec["transcript"]), norm(hyp)) * 100)
            head.train()
            print(f"== epoch {ep} saved; CTC greedy val WER {sum(wers)/len(wers):.1f} ==", flush=True)
        else:
            print(f"== epoch {ep} saved {a.out} ==", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
