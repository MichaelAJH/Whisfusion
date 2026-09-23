cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/sweep.log
for T in 0.7 0.85 0.95; do
  echo "=== threshold $T ===" >> logs/sweep.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --heads_path /tmp/wf_data/edit_heads_v2.pt --out logs/sweep_$T.json --max_files 40 \
    --guard 0.5 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY" >> logs/sweep.log
done
touch logs/SWEEP_DONE
