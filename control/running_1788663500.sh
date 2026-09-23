cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora960.log
$PY -B -u -m src.training.train_cardinality_lora \
  --train_dir /tmp/wf_data/tc100_full,/tmp/wf_data/other500_feats --per_dir_files 10000 \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads_960.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/lora_heads_960.pt \
  --epochs 2 --lr 1e-4 --r 16 --alpha 32 --pos_weight 3.0 --lambda_fill 2.0 --grad_clip 0.5 --seed 42 --log_every 1000 >> logs/lora960.log 2>&1
echo "EXIT=$?" >> logs/lora960.log
touch logs/LORA960_DONE
