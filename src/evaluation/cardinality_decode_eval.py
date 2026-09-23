"""Stage-11 adaptive-cardinality decode + eval with the TRAINED where-head.
Arms per file:
  native  : baseline random-remask decode
  head    : predict del/ins from trained heads, apply edits (with size guard), frozen re-fill
  oracle  : same action space (del + ins-before) but labels from GT alignment = achievable ceiling
Reports mean WER for each. head between native and oracle = realized fraction of the ceiling.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark
from training.train_cardinality_head import (
    EditHeads, attach_hidden_hook, native_decode, content_ids, oracle_labels,
    conf_margin, make_feats, SCHED, K)
from training.lora_inject import inject_lora, load_lora_state
from training.train_ctc_head import CTCHead, TransformerCTCHead, make_head, ctc_greedy
from training.train_fusion_head import FusionHead, fusion_feats
from training.train_seq_head import SeqHead


def norm(t):
    return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


@torch.no_grad()
def refill(model, cond, canvas, fill_mask, config, tok, n_steps=3, seq=256):
    dev = cond.device; mask = config.padded_vocab_size
    cur = canvas.clone().unsqueeze(0); fillm = fill_mask.unsqueeze(0)
    for step in range(n_steps):
        r = SCHED[min(step + 1, len(SCHED) - 1)]
        mi = (torch.rand(1, seq, device=dev) < r) & fillm
        masked = cur.clone(); masked[mi] = mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(idx=masked, condition=cond)
        pred = torch.argmax(logits, -1)
        cur = torch.where(mi, pred, masked)
    return cur[0]


@torch.no_grad()
def score_canvas(model, cond, canvas, config, tok, seq=256):
    """Decoder pseudo-likelihood: mean top-1 prob the model assigns to the committed content
    tokens when it sees the full (unmasked) hypothesis. Higher = model more 'comfortable'."""
    mask = config.padded_vocab_size; pad = tok.pad_token_id
    eot = tok.eos_token_id if tok.eos_token_id is not None else pad
    ids = canvas.tolist(); L = 0
    for i, t in enumerate(ids):
        if i == 0:
            continue
        if t in (pad, eot, mask):
            break
        L += 1
    if L == 0:
        return -1.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(idx=canvas.unsqueeze(0), condition=cond)
    probs = logits[0].float().softmax(-1)
    conf = probs[torch.arange(1, 1 + L, device=canvas.device), canvas[1:1 + L]]
    return float(conf.mean())


def apply_edits(hyp_ids, dele, ins, config, tok, dev, seq=256, guard=0.35):
    mask = config.padded_vocab_size; pad = tok.pad_token_id; bos = tok.bos_token_id or 0
    L = len(hyp_ids)
    n_edits = sum(dele) + sum(ins)
    if L == 0 or n_edits == 0 or n_edits > guard * max(L, 1):
        return None, None  # signal: fall back to native
    toks = [bos]; fill = [False]
    for i in range(L):
        for _ in range(ins[i]):
            toks.append(mask); fill.append(True)
        if not dele[i]:
            toks.append(hyp_ids[i]); fill.append(False)
    toks = toks[:seq]; fill = fill[:seq]
    while len(toks) < seq:
        toks.append(pad); fill.append(False)
    return (torch.tensor(toks, dtype=torch.long, device=dev),
            torch.tensor(fill, dtype=torch.bool, device=dev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True); ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True); ap.add_argument("--heads_path", default=None)
    ap.add_argument("--lora_ckpt", default=None, help="combined LoRA+heads checkpoint")
    ap.add_argument("--ctc_head", default=None, help="CTC head for acoustic placement")
    ap.add_argument("--ctc_cardinality_only", action="store_true", help="only apply insert/delete edits, skip substitution regions")
    ap.add_argument("--fusion_ckpt", default=None, help="fusion edit-head (native uncertainty + CTC signal)")
    ap.add_argument("--seq_ckpt", default=None, help="BiLSTM sequence-context placement head")
    ap.add_argument("--out", default="cardinality_decode.json"); ap.add_argument("--max_files", type=int, default=40)
    ap.add_argument("--guard", type=float, default=0.35)
    ap.add_argument("--del_thresh", type=float, default=0.5)
    ap.add_argument("--ins_thresh", type=float, default=0.5)
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(1)
    model = b.model; config = b.config; tok = b.tokenizer; dev = b.device
    mask = config.padded_vocab_size
    if a.lora_ckpt:
        ck = torch.load(a.lora_ckpt, map_location="cpu", weights_only=False)
        inject_lora(model, r=ck["r"], alpha=ck["alpha"]); model.to(dev)
        load_lora_state(model, ck["lora"])
        heads = EditHeads(d=ck["d"], k=ck["K"]).to(dev); heads.load_state_dict(ck["heads"])
        print(f"loaded LoRA (r={ck['r']}) + heads from {a.lora_ckpt}", flush=True)
    else:
        ck = torch.load(a.heads_path, map_location="cpu", weights_only=False)
        heads = EditHeads(d=ck.get("d", config.n_embd), k=ck.get("K", K)).to(dev)
        heads.load_state_dict(ck["state_dict"])
    model.eval(); heads.eval()
    store = attach_hidden_hook(model)

    ctc_head = None
    if a.ctc_head:
        cc = torch.load(a.ctc_head, map_location="cpu", weights_only=False)
        ctc_head = make_head(cc.get("arch", "mlp"), cc["hidden"]).to(dev)
        ctc_head.load_state_dict(cc["state_dict"]); ctc_head.eval()
        print(f"loaded CTC head from {a.ctc_head}", flush=True)

    fusion = None
    if a.fusion_ckpt:
        fc = torch.load(a.fusion_ckpt, map_location="cpu", weights_only=False)
        fusion = FusionHead(d=fc["d"], k=fc["K"]).to(dev); fusion.load_state_dict(fc["state_dict"]); fusion.eval()
        print(f"loaded fusion head from {a.fusion_ckpt}", flush=True)

    seqh = None
    if a.seq_ckpt:
        sc = torch.load(a.seq_ckpt, map_location="cpu", weights_only=False)
        seqh = SeqHead(d=sc["d"], k=sc["K"]).to(dev); seqh.load_state_dict(sc["state_dict"]); seqh.eval()
        print(f"loaded seq head from {a.seq_ckpt}", flush=True)

    files = sorted(Path(a.data_path).rglob("*.flac"))
    arms = ["native", "head", "oracle"] + (["ctc", "mbr"] if ctc_head is not None else []) \
           + (["fusion"] if fusion is not None else []) + (["seq"] if seqh is not None else []) \
           + (["mbr_multi"] if ctc_head is not None else [])
    agg = {m: [] for m in arms}; rows = []; done = 0
    n_fallback = 0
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
        feats = b.whisper_processor(w.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        cond = b.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
        torch.manual_seed(1234)  # reproducible native decode across arms/runs
        canvas0 = native_decode(model, cond, config, tok)
        hyp_ids = content_ids(canvas0, tok, mask)
        gt_ids = tok.encode(gt, add_special_tokens=False)
        native_str = tok.decode(hyp_ids, skip_special_tokens=True)
        L = len(hyp_ids)
        # hidden states + confidence/margin over the native canvas for the head
        feats = None
        if L > 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(idx=canvas0.unsqueeze(0), condition=cond)
            h_all = store["h"][0].float()
            conf, marg = conf_margin(model, h_all)
            feats = make_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L])
        ctc_ids = None
        if ctc_head is not None:
            with torch.no_grad():
                ctc_ids = ctc_greedy(ctc_head(cond[0].float()))
        row = {"file": path.name, "gt_len": len(gt_ids), "hyp_len": L}
        for m in arms:
            if m == "native" or L == 0:
                hyp = native_str
            elif m == "mbr":  # pick native vs CTC-edited by decoder likelihood
                s_native = score_canvas(model, cond, canvas0, config, tok)
                dele, ins = oracle_labels(hyp_ids, ctc_ids)
                cvs, fm = apply_edits(hyp_ids, dele, ins, config, tok, dev, guard=a.guard)
                if cvs is None:
                    hyp = native_str
                else:
                    out = refill(model, cond, cvs, fm, config, tok) if fm.any() else cvs
                    s_ctc = score_canvas(model, cond, out, config, tok)
                    hyp = (tok.decode(content_ids(out, tok, mask), skip_special_tokens=True)
                           if s_ctc > s_native else native_str)
            elif m == "mbr_multi":  # pool native + ctc-edited + seq-edited, pick best-scoring
                cands = [(canvas0, score_canvas(model, cond, canvas0, config, tok))]
                sources = [oracle_labels(hyp_ids, ctc_ids)]
                if seqh is not None:
                    ctc_del, ctc_ins = oracle_labels(hyp_ids, ctc_ids)
                    ff = fusion_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L], ctc_del, ctc_ins, dev)
                    dl, il = seqh(ff)
                    dp = dl.softmax(-1)[:, 1]; ip = il.softmax(-1)
                    ia = ip.argmax(-1); im = ip.max(-1).values
                    sd = (dp > a.del_thresh).long().tolist()
                    si = torch.where((ia > 0) & (im > a.ins_thresh), ia, torch.zeros_like(ia)).tolist()
                    sources.append((sd, si))
                for dele, ins in sources:
                    cvs, fm = apply_edits(hyp_ids, dele, ins, config, tok, dev, guard=a.guard)
                    if cvs is not None:
                        o = refill(model, cond, cvs, fm, config, tok) if fm.any() else cvs
                        cands.append((o, score_canvas(model, cond, o, config, tok)))
                best_c = max(cands, key=lambda x: x[1])[0]
                hyp = tok.decode(content_ids(best_c, tok, mask), skip_special_tokens=True)
            else:
                if m == "head":
                    dl, il = heads(feats)
                    dp = dl.softmax(-1)[:, 1]              # P(delete)
                    ip = il.softmax(-1)                     # P(insert count)
                    ins_arg = ip.argmax(-1); ins_max = ip.max(-1).values
                    dele = (dp > a.del_thresh).long().tolist()
                    ins = torch.where((ins_arg > 0) & (ins_max > a.ins_thresh),
                                      ins_arg, torch.zeros_like(ins_arg)).tolist()
                elif m == "ctc":  # acoustic placement: align hyp to CTC hypothesis
                    dele, ins = oracle_labels(hyp_ids, ctc_ids, cardinality_only=a.ctc_cardinality_only)
                elif m in ("fusion", "seq"):  # learned fusion / sequence-context head
                    ctc_del, ctc_ins = oracle_labels(hyp_ids, ctc_ids)
                    ff = fusion_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L], ctc_del, ctc_ins, dev)
                    dl, il = (fusion(ff) if m == "fusion" else seqh(ff))
                    dp = dl.softmax(-1)[:, 1]; ip = il.softmax(-1)
                    ins_arg = ip.argmax(-1); ins_max = ip.max(-1).values
                    dele = (dp > a.del_thresh).long().tolist()
                    ins = torch.where((ins_arg > 0) & (ins_max > a.ins_thresh), ins_arg, torch.zeros_like(ins_arg)).tolist()
                else:  # oracle (same action space, unguarded = true ceiling)
                    dele, ins = oracle_labels(hyp_ids, gt_ids)
                g = a.guard if m in ("head", "ctc", "fusion", "seq") else 1.0
                canvas, fillm = apply_edits(hyp_ids, dele, ins, config, tok, dev, guard=g)
                if canvas is None:
                    hyp = native_str
                    if m == "head":
                        n_fallback += 1
                else:
                    out = refill(model, cond, canvas, fillm, config, tok) if fillm.any() else canvas
                    hyp = tok.decode(content_ids(out, tok, mask), skip_special_tokens=True)
            wer = jiwer.wer(norm(gt), norm(hyp)) * 100
            agg[m].append(wer); row[m] = round(wer, 1)
        rows.append(row); done += 1
        print(f"[{done}] {path.name} native={row['native']} head={row['head']} oracle={row['oracle']}", flush=True)
    import numpy as np
    summary = {m: round(float(np.mean(agg[m])), 2) for m in arms}
    summary["head_fallbacks"] = n_fallback; summary["n"] = done
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
