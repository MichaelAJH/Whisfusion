"""Stage-11 960h track: conv CTC trained ON-THE-FLY over raw LibriSpeech audio (no feature
cache -> no storage limit). Encodes Whisper-small features per utterance each step. Lets us
scale the acoustic reference well below native WER, which is the only lever left for near-oracle
placement (Finding 10). Frozen Whisper; only the CTC head trains. Val on cached tc100_val."""
from __future__ import annotations
import argparse, math, random, time
from pathlib import Path
import torch, torch.nn as nn, torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from training.train_ctc_head import make_head, ctc_greedy, VOCAB, BLANK
from transformers import AutoTokenizer

TOKNAME = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
_gt_cache = {}


def get_gt_libri(flac: Path):
    """LibriSpeech GT: sibling <spk>-<chap>.trans.txt, lines 'utt-id TEXT'."""
    stem = flac.stem  # spk-chap-utt
    trans = flac.parent / ("-".join(stem.split("-")[:2]) + ".trans.txt")
    if trans not in _gt_cache:
        d = {}
        try:
            for line in trans.read_text().splitlines():
                k, _, t = line.partition(" ")
                d[k] = t
        except Exception:
            d = {}
        _gt_cache[trans] = d
    return _gt_cache[trans].get(stem, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dirs", required=True, help="comma-separated dirs to rglob *.flac")
    ap.add_argument("--val_dir", default=None, help="cached .pt val dir")
    ap.add_argument("--out", default="/tmp/wf_data/ctc_960.pt"); ap.add_argument("--mirror", default=None)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=640); ap.add_argument("--arch", default="conv")
    ap.add_argument("--log_every", type=int, default=2000); ap.add_argument("--max_files", type=int, default=10**9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None, help="full checkpoint to resume from (restores head, optimizer, epoch, step, RNG)")
    a = ap.parse_args()
    dev = "cuda"
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    print(f"seed={a.seed}", flush=True)
    tok = AutoTokenizer.from_pretrained(TOKNAME)
    proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    wm = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(dev).eval()
    enc = wm.get_encoder()
    for p in wm.parameters(): p.requires_grad_(False)
    head = make_head(a.arch, a.hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    files = []
    for d in a.audio_dirs.split(","):
        files += sorted(Path(d).rglob("*.flac"))
    files = files[:a.max_files]
    total = max(1, len(files) * a.epochs); warmup = int(0.03 * total)
    step = 0; start_epoch = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        head.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"]; step = ck["global_step"]; warmup = ck.get("warmup", warmup)
        try:
            random.setstate(ck["py_rng"]); torch.set_rng_state(ck["torch_rng"].cpu())
            if ck.get("cuda_rng") is not None: torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        except Exception as e:
            print(f"[rng restore warn: {e}]", flush=True)
        print(f"RESUMED from {a.resume}: start_epoch={start_epoch} step={step}", flush=True)
    print(f"on-the-fly CTC: {len(files)} utts, epochs {start_epoch}->{a.epochs}, lr {a.lr}, warmup {warmup}", flush=True)
    t0 = time.time()

    @torch.no_grad()
    def encode(flac):
        w, sr = torchaudio.load(flac)
        if sr != 16000: w = torchaudio.transforms.Resample(sr, 16000)(w)
        if w.shape[0] > 1: w = w.mean(0, keepdim=True)
        feats = proc(w.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        return enc(feats).last_hidden_state[0].float()  # (1500,768)

    for ep in range(start_epoch, a.epochs):
        run = rn = 0.0
        ep_files = files[:]
        random.Random(a.seed * 1000 + ep).shuffle(ep_files)  # deterministic per-epoch shuffle
        for flac in ep_files:
            gt = get_gt_libri(flac)
            if not gt: continue
            tgt = tok.encode(gt, add_special_tokens=False)
            if not tgt: continue
            try:
                feats = encode(flac)
            except Exception:
                continue
            if len(tgt) >= feats.shape[0]: continue
            logits = head(feats); logp = logits.log_softmax(-1).unsqueeze(1)
            loss = ctc(logp, torch.tensor(tgt, device=dev),
                       torch.tensor([feats.shape[0]], device=dev), torch.tensor([len(tgt)], device=dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            lr_scale = min(1.0, (step + 1) / max(1, warmup))
            for g in opt.param_groups: g["lr"] = a.lr * lr_scale
            opt.step()
            run += loss.item(); rn += 1; step += 1
            if step % a.log_every == 0:
                print(f"ep{ep} step{step} ctc={run/rn:.3f} ({rn:.0f}ex {time.time()-t0:.0f}s)", flush=True)
                run = rn = 0.0
        ck = {"state_dict": head.state_dict(), "hidden": a.hidden, "arch": a.arch,
              "vocab": VOCAB, "blank": BLANK,
              # --- resume state ---
              "opt": opt.state_dict(), "epoch": ep + 1, "global_step": step,
              "seed": a.seed, "base_lr": a.lr, "warmup": warmup,
              "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state_all()}
        torch.save(ck, a.out)
        if a.mirror:
            Path(a.mirror).parent.mkdir(parents=True, exist_ok=True)
            try: torch.save(ck, a.mirror)
            except Exception as e: print(f"[mirror {e}]", flush=True)
        if a.val_dir:
            import jiwer, re
            def norm(t): return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())
            vf = sorted(Path(a.val_dir).rglob("*.pt"))[:60]; wers = []
            head.eval()
            with torch.no_grad():
                for f in vf:
                    r = torch.load(f, map_location="cpu", weights_only=False)
                    fe = r["hidden_states"].to(dev).float()
                    hyp = tok.decode(ctc_greedy(head(fe)), skip_special_tokens=True)
                    wers.append(jiwer.wer(norm(r["transcript"]), norm(hyp)) * 100)
            head.train()
            print(f"== epoch {ep} saved; val WER {sum(wers)/len(wers):.1f} ==", flush=True)
        else:
            print(f"== epoch {ep} saved ==", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
