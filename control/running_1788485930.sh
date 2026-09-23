cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctc100.log
$PY -u -m src.training.train_ctc_head --train_dir /tmp/wf_data/tc100_full --val_dir /tmp/wf_data/tc100_val \
  --out /tmp/wf_data/ctc_head_100h.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/ctc_head_100h.pt \
  --arch conv --hidden 640 --epochs 25 --lr 3e-4 --log_every 3000 >> logs/ctc100.log 2>&1
echo "EXIT=$?" >> logs/ctc100.log
touch logs/CTC100_DONE
