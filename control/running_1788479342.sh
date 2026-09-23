cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctc.log
$PY -u -m src.training.train_ctc_head --train_dir /tmp/wf_data/tc100_train --val_dir /tmp/wf_data/tc100_val \
  --out /tmp/wf_data/ctc_head.pt --epochs 6 --lr 3e-4 --hidden 1024 --log_every 400 >> logs/ctc.log 2>&1
echo "EXIT=$?" >> logs/ctc.log
touch logs/CTC_DONE
