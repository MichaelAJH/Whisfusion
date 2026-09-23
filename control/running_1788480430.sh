cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctc3.log
$PY -u -m src.training.train_ctc_head --train_dir /tmp/wf_data/tc100_train --val_dir /tmp/wf_data/tc100_val \
  --out /tmp/wf_data/ctc_head_tf.pt --arch transformer --hidden 512 --epochs 15 --lr 3e-4 --log_every 1583 >> logs/ctc3.log 2>&1
echo "EXIT=$?" >> logs/ctc3.log
touch logs/CTC3_DONE
