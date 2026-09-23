cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ch2.log
echo "=== TRAIN v2 (conf+margin feats, pos_weight 5) ===" >> logs/ch2.log
$PY -u -m src.training.train_cardinality_head --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/edit_heads_v2.pt --epochs 3 --max_files 1583 --lr 1e-3 --pos_weight 5.0 --log_every 400 >> logs/ch2.log 2>&1
echo "=== EVAL v2 (guard 0.5 head, oracle unguarded) ===" >> logs/ch2.log
$PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --heads_path /tmp/wf_data/edit_heads_v2.pt --out logs/cardinality_decode_v2.json --max_files 40 --guard 0.5 >> logs/ch2.log 2>&1
touch logs/CH2_DONE
