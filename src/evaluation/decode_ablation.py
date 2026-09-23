"""Stage-11 Phase-A controlled test: is the cramp/skip failure driven by LENGTH or by
the alignment-free random-remask DECODE? Compares three decode modes on the same files:
  (a) baseline    : authors' random-remask, predicted length (256 canvas, pad-implicit)
  (b) oracle_len  : random-remask but the canvas is fixed to the GT token length
  (c) conf_decode : confidence-guided commit (most-confident-first), predicted length
Reports WER + cramp_hits + skip_flag per mode. conf_decode tests the "right subword is in
top-k, a better decode recovers it" hypothesis; oracle_len tests the length lever.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark


def norm(t):
    t = re.sub(r"[^\w\s]", "", t.lower()); return " ".join(t.split())


def opcodes(gt, hyp):
    out = jiwer.process_words(norm(gt), norm(hyp))
    ins = dele = sub = 0; ops = []
    for c in out.alignments[0]:
        ops.append((c.type, c.ref_start_idx, c.ref_end_idx, c.hyp_start_idx, c.hyp_end_idx))
        if c.type == "insert": ins += c.hyp_end_idx - c.hyp_start_idx
        elif c.type == "delete": dele += c.ref_end_idx - c.ref_start_idx
        elif c.type == "substitute": sub += max(c.ref_end_idx-c.ref_start_idx, c.hyp_end_idx-c.hyp_start_idx)
    return ins, dele, sub, ops


def skip_flag(ops):
    for i, (t, rs, re_, hs, he) in enumerate(ops):
        if t == "insert" and (he - hs) == 1:
            b = ops[i-1] if i > 0 else None; a = ops[i+1] if i+1 < len(ops) else None
            if (b and b[0]=="equal" and b[2]-b[1]>=3) or (a and a[0]=="equal" and a[2]-a[1]>=3):
                return True
    return False


def cramp_hits(tok, gt, ops):
    gw = norm(gt).split(); hits = 0
    for t, rs, re_, hs, he in ops:
        if t in ("substitute", "delete"):
            for w in gw[rs:re_]:
                if len(tok.encode(" "+w, add_special_tokens=False)) >= 2: hits += 1
    return hits


@torch.no_grad()
def decode(bench, cond, mode, gt_len, n_cand=15, n_steps=4, sched=(1.0,0.9,0.85,0.8)):
    dev = cond.device; mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0; seq = 256
    cur = torch.full((n_cand, seq), mask, dtype=torch.long, device=dev); cur[:,0] = bos
    fixed_pad = None
    if mode == "oracle_len":
        L = min(gt_len, seq-1)
        fixed_pad = torch.zeros(seq, dtype=torch.bool, device=dev); fixed_pad[L+1:] = True
        cur[:, L+1:] = pad
    c = cond.expand(n_cand,-1,-1); final_conf=None
    committed = torch.zeros((n_cand, seq), dtype=torch.bool, device=dev); committed[:,0]=True
    if fixed_pad is not None: committed[:, fixed_pad] = True
    for step in range(n_steps):
        if mode == "conf_decode":
            # remask everything not yet committed; commit most-confident half each step
            masked = torch.where(committed, cur, torch.full_like(cur, mask))
            with torch.autocast("cuda", dtype=torch.bfloat16): logits = bench.model(idx=masked, condition=c)
            probs = logits.float().softmax(-1); conf, pred = probs.max(-1)
            pend = ~committed
            k = max(1, int(math.ceil(int(pend[0].sum()) * 0.5))) if step < n_steps-1 else seq
            for b in range(n_cand):
                idxs = pend[b].nonzero(as_tuple=False).flatten()
                if not idxs.numel(): continue
                take = conf[b, idxs].topk(min(k, idxs.numel())).indices
                sel = idxs[take]
                cur[b, sel] = pred[b, sel]; committed[b, sel] = True
            final_conf = conf
        else:
            ratio = sched[step] if step < len(sched) else 0.7
            mi = torch.rand(n_cand, seq, device=dev) < ratio; mi[:,0]=False
            if fixed_pad is not None: mi[:, fixed_pad] = False
            masked = cur.clone(); masked[mi] = mask
            with torch.autocast("cuda", dtype=torch.bfloat16): logits = bench.model(idx=masked, condition=c)
            if step == n_steps-1:
                probs = logits.float().softmax(-1); final_conf, pred = probs.max(-1)
            else: pred = torch.argmax(logits, -1)
            cur = torch.where(mi, pred, masked)
    valid = (cur != pad).float(); avg = (final_conf*valid).sum(1)/valid.sum(1).clamp(min=1)
    best = int(avg.argmax())
    return bench.tokenizer.decode(cur[best].tolist(), skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True); ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True); ap.add_argument("--out", default="ablation.json")
    ap.add_argument("--max_files", type=int, default=90)
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(2); tok = b.tokenizer
    files = sorted(Path(a.data_path).rglob("*.flac"))[:a.max_files]
    modes = ["baseline","oracle_len","conf_decode"]; agg = {m: {"wer":[],"cramp":0,"skip":0,"ins":0,"del":0,"sub":0} for m in modes}
    rows = []; done = 0
    for path in files:
        if done >= 60: break
        try:
            gt = b.get_ground_truth(path)
            if not gt: continue
            w, sr = torchaudio.load(path)
        except Exception as e:
            print("skip", path.name, str(e)[:40], flush=True); continue
        if sr != 16000: w = torchaudio.transforms.Resample(sr,16000)(w)
        if w.shape[0] > 1: w = w.mean(0, keepdim=True)
        feats = b.whisper_processor(w.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(b.device)
        hid = b.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
        gt_len = len(tok.encode(gt, add_special_tokens=False))
        row = {"file": path.name, "gt_len": gt_len}
        for m in modes:
            hyp = decode(b, hid, m, gt_len)
            wer = jiwer.wer(norm(gt), norm(hyp))*100
            ins, dele, sub, ops = opcodes(gt, hyp)
            cr = cramp_hits(tok, gt, ops); sk = skip_flag(ops)
            agg[m]["wer"].append(wer); agg[m]["cramp"]+=cr; agg[m]["skip"]+=int(sk)
            agg[m]["ins"]+=ins; agg[m]["del"]+=dele; agg[m]["sub"]+=sub
            row[m] = {"wer": round(wer,1), "cramp": cr, "skip": sk, "ids": f"{ins}/{dele}/{sub}"}
        rows.append(row); done += 1
        print(f"[{done}] {path.name} base={row['baseline']['wer']} oracle={row['oracle_len']['wer']} conf={row['conf_decode']['wer']}", flush=True)
    import numpy as np
    summary = {m: {"mean_wer": round(float(np.mean(agg[m]["wer"])),2), "cramp": agg[m]["cramp"],
                   "skip_files": agg[m]["skip"], "ins": agg[m]["ins"], "del": agg[m]["del"], "sub": agg[m]["sub"]} for m in modes}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
