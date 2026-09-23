cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora.log
echo "=== JOINT TRAIN LoRA+heads (1583x3) ===" >> logs/lora.log
$PY -u -m src.training.train_cardinality_lora --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads.pt --epochs 3 --max_files 1583 --lr 5e-4 --r 16 --alpha 32 \
  --pos_weight 3.0 --lambda_fill 1.0 --log_every 400 >> logs/lora.log 2>&1
for T in 0.7 0.85 0.95; do
  echo "=== EVAL LoRA thresh $T ===" >> logs/lora.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --out logs/lora_eval_$T.json --max_files 40 \
    --guard 0.5 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY|loaded LoRA" >> logs/lora.log
done
touch logs/LORA_DONE
