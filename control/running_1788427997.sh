cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
rm -rf out/smoke_stage2
$PY -u -m src.training.train_stage2_decoder \
  --train_data_dir data/processed/smoke_train --val_data_dir data/processed/smoke_val \
  --pretrain_path out/whisfusion_stage2_decoder.pt \
  --base_model_path pretrained_models/mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors \
  --out_dir out/smoke_stage2 --num_devices 1 --batch_size 8 --epochs 1 \
  --gradient_accumulation_steps 1 --num_workers 0 --precision bf16-mixed \
  --learning_rate 1e-5 --warmup_ratio 0.1 > logs/train_smoke.log 2>&1
rc=$?; [ $rc -eq 0 ] && touch logs/TRAIN_SMOKE_DONE || touch logs/TRAIN_SMOKE_FAILED
