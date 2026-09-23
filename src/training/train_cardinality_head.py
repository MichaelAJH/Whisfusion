"""Stage-11 adaptive-cardinality: train a small WHERE-to-edit head on the FROZEN Whisfusion
decoder (dodges the full-FT fragility, Finding 1). Two heads on frozen hidden states:
  - del_head  (768->2):   per content token, delete (crammed/spurious) or keep
  - ins_head  (768->K+1): per content token, how many MASK slots to insert BEFORE it
Supervision is the oracle hyp<->GT alignment (difflib opcodes). At inference we apply the
PREDICTED edits and let the frozen decoder re-fill. Only the two heads are trainable.

Data: .pt files {"hidden_states":[1500,768] (Whisper cond), "transcript":str}.
"""
from __future__ import annotations
import argparse, difflib, json, sys, time
from pathlib import Path
import torch, torch.nn as nn
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark

SCHED = (1.0, 0.9, 0.85, 0.8)
K = 2  # max masks inserted at one slot


class EditHeads(nn.Module):
    def __init__(self, d=768, k=K):
        super().__init__()
        self.din = d + 2  # + [confidence, top1-top2 margin]
        self.del_head = nn.Linear(self.din, 2)
        self.ins_head = nn.Linear(self.din, k + 1)

    def forward(self, feats):  # feats: (T, d+2)
        return self.del_head(feats), self.ins_head(feats)


@torch.no_grad()
def conf_margin(model, h_all):
    """Per-position top-1 prob and top1-top2 margin from frozen lm_head over hidden states."""
    logits = model.lm_head(h_all.to(model.lm_head.weight.dtype)).float()
    top2 = logits.softmax(-1).topk(2, dim=-1).values  # (T,2)
    return top2[:, 0], (top2[:, 0] - top2[:, 1])  # conf, margin


def make_feats(h_content, conf_content, margin_content):
    return torch.cat([h_content,
                      conf_content.unsqueeze(-1),
                      margin_content.unsqueeze(-1)], dim=-1)


def attach_hidden_hook(model):
    """Capture the input to lm_head (final hidden states) on each forward."""
    store = {}
    def hook(mod, inp):
        store["h"] = inp[0]
    model.lm_head.register_forward_pre_hook(hook)
    return store


@torch.no_grad()
def native_decode(model, cond, config, tok, n_cand=15, seq=256):
    dev = cond.device; mask = config.padded_vocab_size; pad = tok.pad_token_id
    bos = tok.bos_token_id or 0
    cur = torch.full((n_cand, seq), mask, dtype=torch.long, device=dev); cur[:, 0] = bos
    c = cond.expand(n_cand, -1, -1); fc = None
    for step in range(4):
        r = SCHED[step]; mi = torch.rand(n_cand, seq, device=dev) < r; mi[:, 0] = False
        masked = cur.clone(); masked[mi] = mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(idx=masked, condition=c)
        if step == 3:
            probs = logits.float().softmax(-1); fc, pred = probs.max(-1)
        else:
            pred = torch.argmax(logits, -1)
        cur = torch.where(mi, pred, masked)
    valid = (cur != pad).float(); avg = (fc * valid).sum(1) / valid.sum(1).clamp(min=1)
    best = int(avg.argmax())
    return cur[best]


def content_ids(canvas, tok, mask):
    pad = tok.pad_token_id; eot = tok.eos_token_id if tok.eos_token_id is not None else pad
    out = []
    for i, t in enumerate(canvas.tolist()):
        if i == 0:
            continue
        if t in (pad, eot, mask):
            break
        out.append(t)
    return out


def oracle_labels(hyp_ids, gt_ids, k=K, cardinality_only=False):
    """Return del_labels (len=len(hyp_ids)) and ins_labels (len=len(hyp_ids), inserts BEFORE i).
    cardinality_only=True: only pure insert/delete ops (true count mismatches) -> skip 'replace'
    regions, so a noisy placement source (CTC) does not re-mask correct tokens over substitutions."""
    n = len(hyp_ids)
    dele = [0] * n
    ins = [0] * n  # inserts before token i; trailing inserts (slot n) dropped in v1
    sm = difflib.SequenceMatcher(a=hyp_ids, b=gt_ids, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            pass
        elif op == "delete":
            for i in range(i1, i2):
                dele[i] = 1
        elif op == "insert":
            if i1 < n:
                ins[i1] = min(k, ins[i1] + (j2 - j1))
        elif op == "replace" and not cardinality_only:
            for i in range(i1, i2):
                dele[i] = 1
            if i1 < n:
                ins[i1] = min(k, ins[i1] + (j2 - j1))
    return dele, ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--out", default="/tmp/wf_data/edit_heads.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_files", type=int, default=1583)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--pos_weight", type=float, default=5.0)
    a = ap.parse_args()

    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(1)
    model = b.model; config = b.config; tok = b.tokenizer
    mask = config.padded_vocab_size
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    store = attach_hidden_hook(model)
    dev = b.device
    heads = EditHeads(d=config.n_embd).to(dev)
    opt = torch.optim.AdamW(heads.parameters(), lr=a.lr, weight_decay=1e-4)
    # edits are rare -> upweight positive classes so the head does not collapse to no-op
    del_w = torch.tensor([1.0, a.pos_weight], device=dev)
    ins_w = torch.tensor([1.0] + [a.pos_weight] * K, device=dev)

    files = sorted(Path(a.train_dir).rglob("*.pt"))[:a.max_files]
    print(f"training on {len(files)} files, {a.epochs} epochs, lr {a.lr}", flush=True)
    step = 0; t0 = time.time()
    for ep in range(a.epochs):
        run_d = run_i = run_n = 0.0
        for fp in files:
            try:
                rec = torch.load(fp, map_location="cpu", weights_only=False)
                cond = rec["hidden_states"].to(dev).to(torch.bfloat16).unsqueeze(0)  # [1,1500,768]
                gt = rec["transcript"]
            except Exception:
                continue
            gt_ids = tok.encode(gt, add_special_tokens=False)
            if not gt_ids:
                continue
            canvas = native_decode(model, cond, config, tok)
            hyp_ids = content_ids(canvas, tok, mask)
            if not hyp_ids:
                continue
            dele, ins = oracle_labels(hyp_ids, gt_ids)
            L = len(hyp_ids)
            # forward over the hyp canvas to get hidden states (no grad through frozen model)
            inp = canvas.unsqueeze(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(idx=inp, condition=cond)
            h_all = store["h"][0].float()  # (256, d)
            conf, marg = conf_margin(model, h_all)
            feats = make_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L])  # (L, d+2)
            dl, il = heads(feats)
            dtgt = torch.tensor(dele, device=dev)
            itgt = torch.tensor(ins, device=dev)
            loss_d = nn.functional.cross_entropy(dl, dtgt, weight=del_w)
            loss_i = nn.functional.cross_entropy(il, itgt, weight=ins_w)
            loss = loss_d + loss_i
            opt.zero_grad(); loss.backward(); opt.step()
            run_d += loss_d.item(); run_i += loss_i.item(); run_n += 1; step += 1
            if step % a.log_every == 0:
                print(f"ep{ep} step{step} loss_del={run_d/run_n:.4f} loss_ins={run_i/run_n:.4f} "
                      f"({run_n:.0f} ex, {time.time()-t0:.0f}s)", flush=True)
                run_d = run_i = run_n = 0.0
        torch.save({"state_dict": heads.state_dict(), "K": K, "d": config.n_embd}, a.out)
        print(f"== epoch {ep} done, saved {a.out} ==", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
