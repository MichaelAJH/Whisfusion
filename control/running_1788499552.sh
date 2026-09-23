cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/cardonly.log
for G in 0.2 0.35 0.5; do
  echo "=== cardinality-only CTC placement, guard $G ===" >> logs/cardonly.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt --ctc_cardinality_only \
    --out logs/cardonly_$G.json --max_files 40 --guard $G --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep -E "SUMMARY" >> logs/cardonly.log
done
touch logs/CARDONLY_DONE
