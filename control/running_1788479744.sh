cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctceval.log
for G in 0.3 0.5 0.8; do
  echo "=== CTC-placement eval guard $G ===" >> logs/ctceval.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head.pt \
    --out logs/ctceval_$G.json --max_files 40 --guard $G --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep -E "SUMMARY|loaded" >> logs/ctceval.log
done
touch logs/CTCEVAL_DONE
