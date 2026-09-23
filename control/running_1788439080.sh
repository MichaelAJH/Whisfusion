cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data
[ -f $LOCAL/base.safetensors ] || cp pretrained_models/mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors $LOCAL/base.safetensors
[ -f $LOCAL/ckpt.pt ] || cp out/whisfusion_stage2_decoder.pt $LOCAL/ckpt.pt
rm -rf $LOCAL/out_base $LOCAL/out_sc
COMMON="--train_data_dir $LOCAL/tc100_train --val_data_dir $LOCAL/tc100_val --pretrain_path $LOCAL/ckpt.pt --base_model_path $LOCAL/base.safetensors --num_devices 1 --batch_size 8 --epochs 8 --patience 100 --gradient_accumulation_steps 1 --num_workers 0 --precision bf16-mixed --learning_rate 1e-5 --warmup_ratio 0.1"
$PY -u -m src.training.train_stage2_decoder $COMMON --out_dir $LOCAL/out_base > logs/ft_base.log 2>&1
$PY -u -m src.training.train_stage2_decoder $COMMON --out_dir $LOCAL/out_sc --self_condition --self_condition_prob 0.5 --self_condition_reveal 0.5 > logs/ft_sc.log 2>&1
cp $LOCAL/out_base/ft2-*/model_final.pt $LOCAL/ft_baseline.pt 2>/dev/null && cp $LOCAL/ft_baseline.pt out/ft_baseline.pt 2>/dev/null
cp $LOCAL/out_sc/ft2-*/model_final.pt $LOCAL/ft_selfcond.pt 2>/dev/null && cp $LOCAL/ft_selfcond.pt out/ft_selfcond.pt 2>/dev/null
[ -f $LOCAL/ft_baseline.pt ] && [ -f $LOCAL/ft_selfcond.pt ] && touch logs/FT_DONE || touch logs/FT_FAILED
