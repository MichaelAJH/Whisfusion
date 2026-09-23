cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora_smoke.log
$PY -u -m src.training.train_cardinality_lora --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads_smoke.pt --epochs 1 --max_files 30 --log_every 10 >> logs/lora_smoke.log 2>&1
echo "EXIT=$?" >> logs/lora_smoke.log
touch logs/LORASMOKE_DONE
