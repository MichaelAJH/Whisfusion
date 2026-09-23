cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_smoke
[ -d $LOCAL/smoke_train ] || { mkdir -p $LOCAL/out; cp -r data/processed/smoke_train data/processed/smoke_val $LOCAL/; cp pretrained_models/mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors $LOCAL/base.safetensors; cp out/whisfusion_stage2_decoder.pt $LOCAL/ckpt.pt; }
: > logs/train_smoke.log
$PY -u -m src.training.train_stage2_decoder \
  --train_data_dir $LOCAL/smoke_train --val_data_dir $LOCAL/smoke_val \
  --pretrain_path $LOCAL/ckpt.pt --base_model_path $LOCAL/base.safetensors \
  --out_dir $LOCAL/out_sc --num_devices 1 --batch_size 8 --epochs 1 \
  --gradient_accumulation_steps 1 --num_workers 0 --precision bf16-mixed \
  --learning_rate 1e-5 --warmup_ratio 0.1 \
  --self_condition --self_condition_prob 0.5 --self_condition_reveal 0.5 >> logs/train_smoke.log 2>&1
rc=$?; [ $rc -eq 0 ] && touch logs/TRAIN_SMOKE_DONE || touch logs/TRAIN_SMOKE_FAILED
