"""Baseline: PURE open-weights Whisfusion (base + released stage-2 decoder, NO LoRA) native
decode WER, for the paper's baseline chain (open -> +LoRA -> +LoRA+cardinality)."""
import argparse, re, sys
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark
from training.train_cardinality_head import native_decode, content_ids


def norm(t): return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True); ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True); ap.add_argument("--max_files", type=int, default=200)
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(1)  # NO LoRA injected
    model = b.model; config = b.config; tok = b.tokenizer; mask = config.padded_vocab_size
    files = sorted(Path(a.data_path).rglob("*.flac"))[:a.max_files]
    wers = []; done = 0
    for path in files:
        try:
            gt = b.get_ground_truth(path)
            if not gt: continue
            w, sr = torchaudio.load(path)
        except Exception: continue
        if sr != 16000: w = torchaudio.transforms.Resample(sr, 16000)(w)
        if w.shape[0] > 1: w = w.mean(0, keepdim=True)
        torch.manual_seed(1234)
        feats = b.whisper_processor(w.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_features.to(b.device)
        cond = b.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
        canvas = native_decode(model, cond, config, tok)
        hyp = tok.decode(content_ids(canvas, tok, mask), skip_special_tokens=True)
        wers.append(jiwer.wer(norm(gt), norm(hyp)) * 100); done += 1
    import numpy as np
    print(f"PURE-OPEN-WEIGHTS native WER {a.data_path.split('/')[-1]}: {float(np.mean(wers)):.2f} (n={done})", flush=True)


if __name__ == "__main__":
    main()
