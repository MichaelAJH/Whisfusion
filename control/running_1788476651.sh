cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora_fix.log
$PY -u -m src.training.train_cardinality_lora --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads_fix.pt --epochs 1 --max_files 200 --lr 1e-4 --r 16 --alpha 32 \
  --pos_weight 3.0 --lambda_fill 2.0 --grad_clip 0.5 --log_every 50 >> logs/lora_fix.log 2>&1
echo "EXIT=$?" >> logs/lora_fix.log
touch logs/LORAFIX_DONE
