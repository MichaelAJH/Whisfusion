"""Stage-11 Phase-A diagnostic: run Whisfusion on LibriSpeech test-clean and dump
per-utterance evidence for the length / token-cramping / token-skip hypotheses.

For each file: predicted vs GT text and token ids, predicted length (#non-pad) vs GT
token length, WER + insertion/deletion/substitution breakdown, and — for the best
candidate — the FINAL-STEP top-10 tokens+probs per position around the first
divergence. Also automated flags:
  * length_error = pred_len - gt_len
  * cramping: GT words that tokenize to >=2 subwords AND align to a substitution/
    deletion in the prediction (word needs more slots than it got).
  * skip: a single spurious inserted token followed by a long correct-but-shifted run
    (jiwer opcode 'insert' flanked by 'equal').
Reuses the authors' model loading + Whisper encode via WhisfusionBenchmark.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
import torch
import torchaudio

sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark  # noqa: E402


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


@torch.no_grad()
def generate_with_topk(bench, condition, n_candidates, n_steps, mask_schedule, topk=10):
    """Authors' decode loop + capture of final-step top-k per position (all candidates)."""
    device = condition.device
    mask_token_id = bench.config.padded_vocab_size
    pad_id = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0
    seq_len = 256
    cur = torch.full((n_candidates, seq_len), mask_token_id, dtype=torch.long, device=device)
    cur[:, 0] = bos
    cond = condition.expand(n_candidates, -1, -1)
    final_conf = None
    final_topk_ids = final_topk_p = None
    for step in range(n_steps):
        ratio = mask_schedule[step] if step < len(mask_schedule) else 0.7
        rp = torch.rand(n_candidates, seq_len, device=device)
        mask_idx = rp < ratio
        mask_idx[:, 0] = False
        masked = cur.clone()
        masked[mask_idx] = mask_token_id
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = bench.model(idx=masked, condition=cond)
        if step == n_steps - 1:
            probs = torch.softmax(logits.float(), dim=-1)
            max_p, pred = probs.max(dim=-1)
            final_conf = max_p
            tp, ti = probs.topk(topk, dim=-1)
            final_topk_ids, final_topk_p = ti, tp
        else:
            pred = torch.argmax(logits, dim=-1)
        cur = torch.where(mask_idx, pred, masked)
    valid = (cur != pad_id).float()
    avg_conf = (final_conf * valid).sum(1) / valid.sum(1).clamp(min=1)
    best = int(avg_conf.argmax())
    return {
        "tokens": cur[best].tolist(),
        "topk_ids": final_topk_ids[best].tolist(),   # [256, topk]
        "topk_p": [[round(x, 4) for x in row] for row in final_topk_p[best].tolist()],
        "pad_id": pad_id,
    }


def word_opcodes(gt_norm, hyp_norm):
    """jiwer alignment -> per-op counts and the opcode list."""
    out = jiwer.process_words(gt_norm, hyp_norm)
    ins = del_ = sub = 0
    ops = []
    for chunk in out.alignments[0]:
        ops.append((chunk.type, chunk.ref_start_idx, chunk.ref_end_idx,
                    chunk.hyp_start_idx, chunk.hyp_end_idx))
        n_ref = chunk.ref_end_idx - chunk.ref_start_idx
        n_hyp = chunk.hyp_end_idx - chunk.hyp_start_idx
        if chunk.type == "insert":
            ins += n_hyp
        elif chunk.type == "delete":
            del_ += n_ref
        elif chunk.type == "substitute":
            sub += max(n_ref, n_hyp)
    return {"insertions": ins, "deletions": del_, "substitutions": sub, "ops": ops}


def detect_skip(ops):
    """single-token insertion flanked by equal runs (>=3 words) -> off-by-one skip."""
    for i, (t, *_r) in enumerate(ops):
        if t == "insert" and (_r[3] - _r[2]) == 1:
            before = ops[i - 1] if i > 0 else None
            after = ops[i + 1] if i + 1 < len(ops) else None
            eq_before = before and before[0] == "equal" and (before[2] - before[1]) >= 3
            eq_after = after and after[0] == "equal" and (after[2] - after[1]) >= 3
            if eq_before or eq_after:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--out", default="inspection.json")
    ap.add_argument("--max_files", type=int, default=50)
    ap.add_argument("--n_candidates", type=int, default=15)
    ap.add_argument("--n_steps", type=int, default=4)
    ap.add_argument("--dump_topk_first", type=int, default=8,
                    help="dump full per-position top-k for the first N files")
    args = ap.parse_args()

    bench = WhisfusionBenchmark(args.base_model_path, args.adapter_path)
    bench.warmup(2)
    tok = bench.tokenizer
    files = sorted(Path(args.data_path).rglob("*.flac"))[: args.max_files]
    rows = []
    for fi, path in enumerate(files):
        if len(rows) >= 60:
            break
        try:
            gt = bench.get_ground_truth(path)
            if not gt:
                continue
            wav, sr = torchaudio.load(path)
        except Exception as e:
            print(f"skip {path.name}: {str(e)[:50]}", flush=True)
            continue
        if sr != 16000:
            wav = torchaudio.transforms.Resample(sr, 16000)(wav)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        audio = wav.squeeze().numpy()
        feats = bench.whisper_processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(bench.device)
        hidden = bench.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
        gen = generate_with_topk(bench, hidden, args.n_candidates, args.n_steps,
                                 [1.0, 0.9, 0.85, 0.8])
        toks = gen["tokens"]
        pad_id = gen["pad_id"]
        non_pad = [t for t in toks if t != pad_id and t != (tok.bos_token_id or 0)]
        hyp = tok.decode(toks, skip_special_tokens=True)
        gt_ids = tok.encode(gt, add_special_tokens=False)
        gt_norm, hyp_norm = normalize(gt), normalize(hyp)
        oc = word_opcodes(gt_norm, hyp_norm)
        wer = jiwer.wer(gt_norm, hyp_norm) * 100
        # cramping: GT words needing >=2 subwords that align to sub/delete
        gt_words = gt_norm.split()
        multi = sum(1 for w in gt_words if len(tok.encode(" " + w, add_special_tokens=False)) >= 2)
        cramp_hits = 0
        for t, rs, re_, hs, he in oc["ops"]:
            if t in ("substitute", "delete"):
                for w in gt_words[rs:re_]:
                    if len(tok.encode(" " + w, add_special_tokens=False)) >= 2:
                        cramp_hits += 1
        row = {
            "file": path.name, "gt": gt, "hyp": hyp,
            "gt_token_len": len(gt_ids), "pred_token_len": len(non_pad),
            "length_error": len(non_pad) - len(gt_ids),
            "wer": round(wer, 1), **{k: oc[k] for k in ("insertions", "deletions", "substitutions")},
            "skip_flag": detect_skip(oc["ops"]),
            "multi_subword_words": multi, "cramp_hits": cramp_hits,
        }
        if fi < args.dump_topk_first:
            row["tokens"] = toks
            row["topk_tokens"] = [[tok.decode([i]) for i in ids] for ids in gen["topk_ids"]]
            row["topk_p"] = gen["topk_p"]
            row["gt_token_strs"] = [tok.decode([i]) for i in gt_ids]
        rows.append(row)
        print(f"[{fi}] len gt={row['gt_token_len']} pred={row['pred_token_len']} "
              f"d={row['length_error']:+d} wer={row['wer']} I/D/S={row['insertions']}/"
              f"{row['deletions']}/{row['substitutions']} skip={row['skip_flag']} "
              f"cramp={row['cramp_hits']}", flush=True)

    import numpy as np
    fin = [r for r in rows]
    summary = {
        "n": len(fin),
        "mean_wer": float(np.mean([r["wer"] for r in fin])) if fin else 0,
        "mean_length_error": float(np.mean([r["length_error"] for r in fin])) if fin else 0,
        "over_generation_files": sum(1 for r in fin if r["length_error"] > 1),
        "under_generation_files": sum(1 for r in fin if r["length_error"] < -1),
        "total_insertions": sum(r["insertions"] for r in fin),
        "total_deletions": sum(r["deletions"] for r in fin),
        "total_substitutions": sum(r["substitutions"] for r in fin),
        "skip_flag_files": sum(1 for r in fin if r["skip_flag"]),
        "total_cramp_hits": sum(r["cramp_hits"] for r in fin),
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
