cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
cp models_stage11/ctc_head_100h_best.pt /tmp/wf_data/ctc_head_100h_best.pt 2>/dev/null
: > logs/eval100.log
for G in 0.2 0.35 0.5; do
  echo "=== 100h CTC (6.5%) placement, guard $G ===" >> logs/eval100.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
    --out logs/eval100_$G.json --max_files 40 --guard $G --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep -E "SUMMARY|loaded" >> logs/eval100.log
done
touch logs/EVAL100_DONE
