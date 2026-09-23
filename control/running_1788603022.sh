cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctc960.log
$PY -B -u -m src.training.train_ctc_onthefly \
  --audio_dirs /tmp/wf_data/audio_tc100,/tmp/wf_data/LibriSpeech/train-clean-360,/tmp/wf_data/LibriSpeech/train-other-500 \
  --val_dir /tmp/wf_data/dev_clean_feats --arch conv --hidden 640 \
  --out /tmp/wf_data/ctc_960h.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/ctc_960h.pt \
  --epochs 5 --lr 3e-4 --seed 42 --log_every 5000 >> logs/ctc960.log 2>&1
echo "EXIT=$?" >> logs/ctc960.log
touch logs/CTC960_DONE
