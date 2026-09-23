cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/fusmoke.log
$PY -u -m src.training.train_fusion_head --train_dir /tmp/wf_data/tc100_full \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
  --out /tmp/wf_data/fusion_smoke.pt --epochs 1 --max_files 30 --log_every 10 >> logs/fusmoke.log 2>&1
echo "EXIT=$?" >> logs/fusmoke.log
touch logs/FUSMOKE_DONE
