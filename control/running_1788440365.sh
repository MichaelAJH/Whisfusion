cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data
: > logs/eval_ft.log
for arm in baseline selfcond; do
  echo "=== eval $arm ===" >> logs/eval_ft.log
  $PY -u src/evaluation/inspect_whisfusion.py \
    --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path $LOCAL/base.safetensors \
    --adapter_path $LOCAL/ft_${arm}.pt \
    --out logs/inspect_ft_${arm}.json --max_files 90 --dump_topk_first 3 >> logs/eval_ft.log 2>&1
done
[ -s logs/inspect_ft_baseline.json ] && [ -s logs/inspect_ft_selfcond.json ] && touch logs/EVAL_DONE || touch logs/EVAL_FAILED
