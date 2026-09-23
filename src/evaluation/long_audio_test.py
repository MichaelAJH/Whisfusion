"""Stage-11 Phase-A long-audio diagnostic (native decode regime). LibriSpeech test-clean
is short, so build longer clips by concatenating consecutive same-(speaker,chapter)
utterances (0.3s silence between) to hit increasing durations / token lengths, and run the
UNCHANGED baseline decoder. Tests whether the implicit-length mechanism degrades with length
and, crucially, what happens as the GT token count approaches / exceeds the fixed 256 canvas.
Reports WER + length-error binned by duration and by gt_token_len (<128, 128-200, 200-256, >256).
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark


def norm(t):
    return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


@torch.no_grad()
def decode(bench, cond, n_cand=15, n_steps=4, sched=(1.0, 0.9, 0.85, 0.8)):
    dev = cond.device; mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0; seq = 256
    cur = torch.full((n_cand, seq), mask, dtype=torch.long, device=dev); cur[:, 0] = bos
    c = cond.expand(n_cand, -1, -1); fc = None
    for step in range(n_steps):
        r = sched[step] if step < len(sched) else 0.7
        mi = torch.rand(n_cand, seq, device=dev) < r; mi[:, 0] = False
        masked = cur.clone(); masked[mi] = mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = bench.model(idx=masked, condition=c)
        if step == n_steps - 1:
            probs = logits.float().softmax(-1); fc, pred = probs.max(-1)
        else:
            pred = torch.argmax(logits, -1)
        cur = torch.where(mi, pred, masked)
    valid = (cur != pad).float(); avg = (fc * valid).sum(1) / valid.sum(1).clamp(min=1)
    best = int(avg.argmax())
    return bench.tokenizer.decode(cur[best].tolist(), skip_special_tokens=True)


def len_bin(n):
    if n < 128: return "<128"
    if n < 200: return "128-200"
    if n <= 256: return "200-256"
    return ">256(overflow)"


def dur_bin(s):
    if s <= 10: return "0-10s"
    if s <= 20: return "10-20s"
    if s <= 30: return "20-30s"
    return "30s+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True); ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True); ap.add_argument("--out", default="long_audio.json")
    ap.add_argument("--groups", type=int, default=12, help="how many (speaker,chapter) groups")
    ap.add_argument("--concat", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(2); tok = b.tokenizer
    # group consecutive utterances by (speaker,chapter)
    files = sorted(Path(a.data_path).rglob("*.flac"))
    groups = defaultdict(list)
    for f in files:
        groups[(f.parent.parent.name, f.parent.name)].append(f)
    gkeys = [k for k in sorted(groups) if len(groups[k]) >= max(a.concat)][: a.groups]
    sil = torch.zeros(int(0.3 * 16000))
    rows = []
    for gk in gkeys:
        gfiles = sorted(groups[gk])
        for n in a.concat:
            wavs = []; gts = []; ok = True
            for f in gfiles[:n]:
                try:
                    w, sr = torchaudio.load(f)
                except Exception:
                    ok = False; break
                if sr != 16000: w = torchaudio.transforms.Resample(sr, 16000)(w)
                if w.shape[0] > 1: w = w.mean(0, keepdim=True)
                g = b.get_ground_truth(f)
                if not g: ok = False; break
                wavs.append(w.squeeze()); gts.append(g)
            if not ok or not wavs: continue
            audio = torch.cat([x for pair in zip(wavs, [sil] * len(wavs)) for x in pair]).numpy()
            dur = len(audio) / 16000
            gt = " ".join(gts)
            feats = b.whisper_processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(b.device)
            hid = b.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
            hyp = decode(b, hid)
            wer = jiwer.wer(norm(gt), norm(hyp)) * 100
            gl = len(tok.encode(gt, add_special_tokens=False))
            pl = len([t for t in tok.encode(hyp, add_special_tokens=False)])
            rows.append({"group": "-".join(gk), "n_concat": n, "dur_s": round(dur, 1),
                         "gt_len": gl, "pred_len": pl, "len_err": pl - gl,
                         "wer": round(wer, 1), "dur_bin": dur_bin(dur), "len_bin": len_bin(gl)})
            print(f"{'-'.join(gk)} n={n} dur={dur:.0f}s gt_len={gl} pred_len={pl} wer={wer:.1f} [{len_bin(gl)}]", flush=True)
    import numpy as np
    def agg(key):
        d = defaultdict(list)
        for r in rows: d[r[key]].append(r)
        return {k: {"n": len(v), "mean_wer": round(float(np.mean([x["wer"] for x in v])), 1),
                    "mean_len_err": round(float(np.mean([x["len_err"] for x in v])), 1),
                    "mean_gt_len": round(float(np.mean([x["gt_len"] for x in v])), 0)}
                for k, v in sorted(d.items())}
    summary = {"by_duration": agg("dur_bin"), "by_gt_len": agg("len_bin"), "n_rows": len(rows)}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
