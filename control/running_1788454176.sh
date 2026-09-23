cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ch_full.log
echo "=== TRAIN cardinality heads (1583 files x3) ===" >> logs/ch_full.log
$PY -u -m src.training.train_cardinality_head --train_dir /tmp/wf_data/tc100_train \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/edit_heads.pt --epochs 3 --max_files 1583 --lr 1e-3 --log_every 200 >> logs/ch_full.log 2>&1
echo "=== EVAL native vs head vs oracle (40 test-clean) ===" >> logs/ch_full.log
$PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --heads_path /tmp/wf_data/edit_heads.pt --out logs/cardinality_decode.json --max_files 40 >> logs/ch_full.log 2>&1
touch logs/CHFULL_DONE
