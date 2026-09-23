cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/card_oracle.log
$PY -u src/evaluation/cardinality_oracle.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out logs/cardinality_oracle.json --max_files 40 >> logs/card_oracle.log 2>&1
touch logs/CARD_DONE
