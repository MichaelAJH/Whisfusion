"""Stage-11 adaptive-cardinality FEASIBILITY probe (no training).

Thesis (user's fractional origin): cramp/skip come from a fixed flat canvas that gives no
room to insert a dropped subword or delete a spurious one. If we could adjust cardinality
between decode passes -- insert a MASK slot where a piece was crammed, delete a spurious slot
-- and let the model RE-FILL, the globally-correct segmentation should be recoverable.

This probe uses an ORACLE to decide WHERE to edit (align the native hypothesis to GT), then
lets the FROZEN model decide WHAT to fill. It measures the ceiling of the approach with zero
training. Three arms per file:
  (a) native            : authors' random-remask decode (baseline)
  (b) remask_equal_len  : re-mask the substituted/crammed regions but KEEP hyp length
                          (isolates "just re-decode harder" WITHOUT cardinality)
  (c) oracle_cardinality: insert/delete MASK slots so the canvas matches GT structure/length,
                          then re-fill (the actual make-room intervention)
If (c) >> (b) and (a), cardinality per se is the lever and a WHERE-head is worth training.
"""
from __future__ import annotations
import argparse, difflib, json, re, sys
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark

SCHED = (1.0, 0.9, 0.85, 0.8)


def norm(t):
    return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


@torch.no_grad()
def native_decode(bench, cond, n_cand=15, seq=256):
    """Authors' decode. Returns best candidate token canvas (seq,) and per-pos confidence."""
    dev = cond.device; mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0
    cur = torch.full((n_cand, seq), mask, dtype=torch.long, device=dev); cur[:, 0] = bos
    c = cond.expand(n_cand, -1, -1); fc = None
    for step in range(4):
        r = SCHED[step]; mi = torch.rand(n_cand, seq, device=dev) < r; mi[:, 0] = False
        masked = cur.clone(); masked[mi] = mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = bench.model(idx=masked, condition=c)
        if step == 3:
            probs = logits.float().softmax(-1); fc, pred = probs.max(-1)
        else:
            pred = torch.argmax(logits, -1)
        cur = torch.where(mi, pred, masked)
    valid = (cur != pad).float(); avg = (fc * valid).sum(1) / valid.sum(1).clamp(min=1)
    best = int(avg.argmax())
    return cur[best], fc[best]


@torch.no_grad()
def refill(bench, cond, canvas, fill_mask, n_steps=3, seq=256):
    """Re-fill ONLY positions where fill_mask is True; keep committed tokens frozen.
    canvas: (seq,) long with MASK id already at fill positions. Single candidate."""
    dev = cond.device; mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    cur = canvas.clone().unsqueeze(0)
    c = cond
    fillm = fill_mask.unsqueeze(0)
    for step in range(n_steps):
        # progressively commit: remask a shrinking fraction of the still-fill region
        r = SCHED[min(step + 1, len(SCHED) - 1)]  # 0.9,0.85,0.8 (skip full remask; keep anchors)
        mi = (torch.rand(1, seq, device=dev) < r) & fillm
        masked = cur.clone(); masked[mi] = mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = bench.model(idx=masked, condition=c)
        pred = torch.argmax(logits, -1)
        cur = torch.where(mi, pred, masked)
    return cur[0]


def content_ids(canvas, bos, pad, mask, eot):
    """Extract the content token ids (positions after bos, up to first pad/eot)."""
    ids = canvas.tolist()
    out = []
    for i, t in enumerate(ids):
        if i == 0:
            continue
        if t in (pad, eot, mask):
            break
        out.append(t)
    return out


def build_edited_canvas(bench, hyp_ids, gt_ids, mode, seq=256):
    """Return (canvas, fill_mask) applying the chosen edit using the hyp<->gt alignment.
    committed (equal) tokens are kept; edited regions become MASK to be re-filled."""
    mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0
    dev = bench.device
    toks = [bos]; fill = [False]
    sm = difflib.SequenceMatcher(a=hyp_ids, b=gt_ids, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for t in hyp_ids[i1:i2]:
                toks.append(t); fill.append(False)
        elif op == "replace":
            n = (j2 - j1) if mode == "oracle_cardinality" else (i2 - i1)
            for _ in range(n):
                toks.append(mask); fill.append(True)
        elif op == "delete":  # hyp has extra tokens
            if mode == "oracle_cardinality":
                pass  # drop the spurious slots (make cardinality smaller)
            else:
                for _ in range(i2 - i1):
                    toks.append(mask); fill.append(True)  # keep length: re-mask them
        elif op == "insert":  # gt has extra tokens hyp missed (the crammed piece)
            if mode == "oracle_cardinality":
                for _ in range(j2 - j1):
                    toks.append(mask); fill.append(True)  # make room
            else:
                pass  # equal-length arm cannot add room
    toks = toks[:seq]; fill = fill[:seq]
    while len(toks) < seq:
        toks.append(pad); fill.append(False)
    canvas = torch.tensor(toks, dtype=torch.long, device=dev)
    fill_mask = torch.tensor(fill, dtype=torch.bool, device=dev)
    return canvas, fill_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True); ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True); ap.add_argument("--out", default="cardinality_oracle.json")
    ap.add_argument("--max_files", type=int, default=40)
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(2); tok = b.tokenizer
    mask = b.config.padded_vocab_size; pad = tok.pad_token_id; bos = tok.bos_token_id or 0
    eot = tok.eos_token_id if tok.eos_token_id is not None else pad
    files = sorted(Path(a.data_path).rglob("*.flac"))
    arms = ["native", "remask_equal_len", "oracle_cardinality"]
    agg = {m: [] for m in arms}; rows = []; done = 0
    for path in files:
        if done >= a.max_files:
            break
        try:
            gt = b.get_ground_truth(path)
            if not gt:
                continue
            w, sr = torchaudio.load(path)
        except Exception:
            continue
        if sr != 16000:
            w = torchaudio.transforms.Resample(sr, 16000)(w)
        if w.shape[0] > 1:
            w = w.mean(0, keepdim=True)
        feats = b.whisper_processor(w.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(b.device)
        cond = b.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
        canvas0, _ = native_decode(b, cond)
        hyp_ids = content_ids(canvas0, bos, pad, mask, eot)
        gt_ids = tok.encode(gt, add_special_tokens=False)
        native_str = tok.decode(hyp_ids, skip_special_tokens=True)
        row = {"file": path.name, "gt_len": len(gt_ids), "hyp_len": len(hyp_ids)}
        for m in arms:
            if m == "native":
                hyp = native_str
            else:
                canvas, fillm = build_edited_canvas(b, hyp_ids, gt_ids, m)
                if fillm.any():
                    out = refill(b, cond, canvas, fillm)
                else:
                    out = canvas
                hyp = tok.decode(content_ids(out, bos, pad, mask, eot), skip_special_tokens=True)
            wer = jiwer.wer(norm(gt), norm(hyp)) * 100
            agg[m].append(wer); row[m] = round(wer, 1)
        rows.append(row); done += 1
        print(f"[{done}] {path.name} native={row['native']} equal_remask={row['remask_equal_len']} card={row['oracle_cardinality']}", flush=True)
    import numpy as np
    summary = {m: round(float(np.mean(agg[m])), 2) for m in arms}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY (mean WER):", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
