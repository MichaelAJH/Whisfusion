cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data; rm -rf $LOCAL/probe; : > logs/probe_train.log
$PY -u -m src.training.train_stage2_decoder \
  --train_data_dir $LOCAL/tc100_train --val_data_dir $LOCAL/tc100_val \
  --pretrain_path $LOCAL/ckpt.pt --base_model_path $LOCAL/base.safetensors \
  --out_dir $LOCAL/probe --num_devices 1 --batch_size 8 --epochs 2 --patience 100 \
  --gradient_accumulation_steps 1 --num_workers 0 --precision bf16-mixed \
  --learning_rate 1e-6 --warmup_ratio 0.1 --min_mask_ratio 0.7 --max_mask_ratio 1.0 >> logs/probe_train.log 2>&1
cp $LOCAL/probe/ft2-*/model_final.pt $LOCAL/probe_model.pt 2>/dev/null
$PY -u src/evaluation/inspect_whisfusion.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path $LOCAL/base.safetensors --adapter_path $LOCAL/probe_model.pt \
  --out logs/inspect_probe.json --max_files 40 --dump_topk_first 0 >> logs/probe_train.log 2>&1
[ -s logs/inspect_probe.json ] && touch logs/PROBE_DONE || touch logs/PROBE_FAILED
