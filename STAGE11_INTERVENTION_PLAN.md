# Stage 11 — Whisfusion: diagnosis → trained intervention plan

## Phase A diagnosis (established on the v1 public model, patched env, WER≈6% on a
## 60-file test-clean subset = patch validated)

**Failure profile (baseline, native decode):** errors are substitution-dominated
(≈77 sub / 13 del / 10 ins over 60 files); length is roughly right on clean short audio
(mean length-error ≈0, 27/60 exact). So gross length is NOT the bottleneck there.

**Two confirmed micro-failures (user hypotheses):**
- **Token cramping** (~90 hits/60 files): multi-subword words drop a piece
  (TORTOISE→TORTOSE, THOUGH→THUGH).
- **Token skip / off-by-one** (8/60 files): a spurious inserted piece shifts the suffix
  (KEENER→KEEN HER); the shifted-but-correct suffix keeps high confidence, so nothing
  corrects it.

**Mechanism (top-k dig):** at error positions the correct subword is usually IN the model's
top-k but not top-1 — the model commits an inconsistent subword *segmentation* under the
alignment-free 256-flat-canvas random-remask decode. It has the knowledge; the decode regime
loses it.

**Decode-time interventions do NOT work (ablation, arms marked INVALID):** oracle-length and
confidence-first commit both catastrophically under-generate — the model is tightly coupled to
its training regime (256 flat canvas, random remask, implicit trailing pad; pad is its
highest-confidence token). Echoes Phase-1: frozen-model decode-time swaps don't convert. The
fix must be TRAINED into the adapter.

## Open diagnostic (Phase A, running): long-audio in the native regime
Concatenated same-speaker clips to push GT token length toward/over the 256 canvas; measures
WER + length-error by duration and by gt_len bin (<128 / 128-200 / 200-256 / >256-overflow).
Confirms whether the fixed canvas is the long-form limiter (the paper's 15.9%@20-30s cliff).

## Phase B — trained intervention (the real experiment)

Editable surface: the 42.5M cross-attention adapter (+ optionally the SMDM-170M decoder via
LoRA); base encoder frozen. 4×A100-40GB feasible; ~700GB LibriSpeech-960 for full training.

Candidate interventions, each a preregistered arm vs the baseline adapter, retrained under the
new scheme (NOT decode-time):
1. **Confidence-aware / iterative-anchored decoding trained in** — train with a
   commit-most-confident-first schedule (pad excluded from early commits) so the model learns
   coherent left-anchored segmentation instead of random-remask. Directly targets cramp/skip.
2. **Explicit length/occupancy head** — predict transcript token length from the Whisper
   acoustic features; decode an adaptive canvas (our Stage-5/6 signed-delta/occupancy head,
   which hit width-exact 1.0 on the edit task). Targets the long-form canvas-overflow cliff.
3. **Segmentation-robustness objective** — penalize inconsistent subword compositions
   (e.g., character-level auxiliary loss or a boundary-consistency term) so parallel commits
   compose into valid words. Targets cramp/skip at the source.

**Gates (preregister):** overall WER, long-audio (20-30s) WER, and cramp/skip counts vs the
baseline adapter at matched steps + matched decode budget. Arm 1 is primary (cheapest, targets
the dominant clean-audio failure); arm 2 for the long-form cliff; arm 3 if 1 is insufficient.

**Data question to resolve first:** confirm we can retrain (adapter code exists:
scripts/03_train_stage1_adapter.sh, 04_train_stage2_decoder.py) and that the 700GB corpus is
obtainable on this cluster (disk oscillates; may need a subset). Start with a small-subset
retrain of arm 1 as a feasibility smoke before committing to full training.

**Novelty:** trained confidence-aware/segmentation-robust decoding + explicit length for
diffusion ASR — turning the program's cardinality result into a real-system WER fix, grounded
in the co-author's inference observation.

## Phase A RESULTS (confirmed, 2026-09-03) — env patch validated (WER 6.35% test-clean subset)
- Short audio (<30s): WER ~6%; dominant failure = subword cramp/skip (segmentation under
  alignment-free parallel decode; correct piece in top-k ~60%+). Substitution-dominated
  (77 sub / 13 del / 10 ins over 60 files).
- Long audio (>30s): catastrophic (WER by gt_len: <128=7.1%, 128-200=27.3%, 200-256=57.1%,
  >256=77.4%; output length saturates ~150 tokens). CAUSE = Whisper 30s encoder window
  (condition fixed at 1500 frames; WhisperProcessor truncates to 30s), not the decoder canvas.
  30s CHUNKING recovers ~30 WER pts (72.2 -> 41.8, 9/9 clips) -> long-form is a systems
  (chunk+stitch) fix, NOT a retrain.
- Decode-time interventions (oracle-length, confidence-first) BREAK the model (regime-coupled)
  -> any decoder fix must be TRAINED in.

## Phase B target (finalized): trained cramp/skip decoder fix on SHORT audio
Needs only train-clean-100 (~6GB), not the 700GB long-form corpus. Long-form handled by
chunking in parallel. Sequence: (1) download+preprocess train-clean-100 (Whisper-encode ->
.pt), (2) smoke the repo training pipeline in the patched env, (3) implement the intervention
(confidence-aware/left-anchored decode curriculum and/or segmentation-consistency loss),
(4) short retrain of the 42.5M adapter, (5) gate cramp/skip + WER vs baseline adapter.
