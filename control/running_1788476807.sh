cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora2.log
echo "=== JOINT TRAIN (fixed: clip0.5 lr1e-4 lam2) 1583x3 ===" >> logs/lora2.log
$PY -u -m src.training.train_cardinality_lora --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads.pt --epochs 3 --max_files 1583 --lr 1e-4 --r 16 --alpha 32 \
  --pos_weight 3.0 --lambda_fill 2.0 --grad_clip 0.5 --log_every 400 >> logs/lora2.log 2>&1
for T in 0.6 0.75 0.9; do
  echo "=== EVAL LoRA thresh $T ===" >> logs/lora2.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --out logs/lora2_eval_$T.json --max_files 40 \
    --guard 0.5 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY|loaded LoRA" >> logs/lora2.log
done
touch logs/LORA2_DONE
