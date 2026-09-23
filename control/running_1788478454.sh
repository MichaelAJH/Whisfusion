cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lowt.log
for T in 0.15 0.3 0.45; do
  echo "=== EVAL LoRA thresh $T ===" >> logs/lowt.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --out logs/lowt_eval_$T.json --max_files 40 \
    --guard 0.6 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY" >> logs/lowt.log
done
touch logs/LOWT_DONE
