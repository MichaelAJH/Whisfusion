# Stage-11 960h CTC run — reproducibility record

Paper-oriented run of the acoustic-cardinality reference (CTC) that feeds MBR-selected
cardinality editing of the Whisfusion diffusion decoder.

## Data (LibriSpeech, node-local `/tmp/wf_data`, verified 2026-09-05)
- **Train (960h, 281,241 utts):** train-clean-100 (28,539) + train-clean-360 (104,014) + train-other-500 (148,688).
- **Val monitor (held-out):** dev-clean (2,703) — cached features `dev_clean_feats/`.
- **Checkpoint selection:** dev-clean (2,703) + dev-other (2,864).
- **Final test:** test-clean (2,620) + test-other (2,939).
- **Integrity verified:** all flac counts == canonical LibriSpeech; 0 missing transcripts; all sets decode at 16 kHz (soundfile backend).
- **No leakage (verified):** train ∩ {dev-clean, dev-other, test-clean, test-other} = ∅ by BOTH speaker id and utterance id; train-100/360/500 mutually disjoint.

## Model
- Encoder: **frozen Whisper-small** (`openai/whisper-small`), 1500×768 features, encoded **on-the-fly** per utterance (no feature cache).
- CTC head: **conv (Wav2Letter/QuartzNet-style)** — Conv1d(768→640,1) + 6 residual blocks [Conv1d k=5 + BatchNorm + GELU + Dropout0.1] + Conv1d(640→vocab+1). Output space = TinyLlama vocab (32000) + blank(=32000).
- Tokenizer: TinyLlama-1.1B (matches the diffusion decoder's tokenizer).

## Training hyperparameters
- Loss: CTC (blank=32000, zero_infinity). Optimizer AdamW, lr **3e-4**, weight_decay 1e-4.
- LR warmup: linear over 3% of total steps. Grad clip: **1.0**.
- **Seed 42** (python/torch/cuda); **deterministic per-epoch shuffle** `Random(seed*1000+epoch)`.
- Epochs: 5. One utterance per step (batch 1). Whisper frozen; only CTC head trains.
- Checkpoints: every epoch saved to `/home/.../models_stage11/ctc_960h_ep{N}.pt` (durable, survives node `/tmp`).

## Evaluation pipeline (per utterance, `cardinality_decode_eval.py`)
1. Native diffusion decode: 256-token canvas, 4 random-remask steps (schedule 1.0/0.9/0.85/0.8), 15 candidates, MBR-by-confidence. Seeded `torch.manual_seed(1234)` for reproducibility.
2. CTC greedy decode of the Whisper features → reference hypothesis.
3. Align native hyp ↔ CTC hyp (difflib) → per-position delete/insert (cardinality) edits; guard 0.5.
4. Apply edits → frozen **LoRA filler** re-fills masked/inserted slots.
5. **MBR selection:** score native vs CTC-edited hypothesis by decoder pseudo-likelihood (mean top-1 prob over committed tokens on a full-canvas forward); keep the higher.
- Arms reported: native, ctc(greedy-placement), mbr, oracle(GT-placement upper bound).
- WER: normalized (lowercase, strip punctuation), `jiwer`.

## Selection & reporting protocol
- Rank ep1..ep5 by **mean MBR over dev-clean + dev-other**; pick best (no selecting on test).
- Report the winner's **test-clean and test-other** WER (native / ctc / mbr / oracle), n=full or large sample.

## Resuming / adding epochs on a new GPU job
Each epoch checkpoint (`ctc_960h_ep{N}.pt`, and `ctc_960h.pt`) is a **full resumable state**:
head weights, AdamW optimizer state, next-epoch index, global step, warmup, base_lr, seed, and
python/torch/cuda RNG states. To add epochs on a fresh job:
```
python -m src.training.train_ctc_onthefly \
  --audio_dirs <same 3 dirs> --val_dir /tmp/wf_data/dev_clean_feats --arch conv --hidden 640 \
  --resume /home/.../models_stage11/ctc_960h_ep{last}.pt --epochs <new_total> \
  --lr 3e-4 --seed 42 --out ... --mirror ...
```
`--epochs` is the TARGET total; training continues from the saved epoch. Warmup already elapsed
(42,186 steps) so LR stays flat at 3e-4. RNG + optimizer are restored for exact continuation.
Throughput ~20.2 utt/s (~3.87 h/epoch). Data must be re-staged to node /tmp on the new job.

## Prior context
- Frozen LoRA filler (`lora_heads.pt`, r=16) trained on 100h; oracle-fill ceiling established.
- Measurement note: earlier 5.42/4.93 numbers were a sorted 40-file (single-speaker) subset; all 960h-run numbers use multi-speaker dev/test.
