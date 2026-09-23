cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/ctc460.log
$PY -u -m src.training.train_ctc_onthefly \
  --audio_dirs /tmp/wf_data/audio_tc100,/tmp/wf_data/LibriSpeech/train-clean-360 \
  --val_dir /tmp/wf_data/tc100_val --arch conv --hidden 640 \
  --out /tmp/wf_data/ctc_460h.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/ctc_460h.pt \
  --epochs 8 --lr 3e-4 --log_every 4000 >> logs/ctc460.log 2>&1
echo "EXIT=$?" >> logs/ctc460.log
touch logs/CTC460_DONE
