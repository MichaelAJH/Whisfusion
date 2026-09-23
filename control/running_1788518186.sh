cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/otfsmoke.log
$PY -u -m src.training.train_ctc_onthefly --audio_dirs /tmp/wf_data/audio_tc100 \
  --out /tmp/wf_data/ctc_otf_smoke.pt --epochs 1 --max_files 40 --log_every 10 >> logs/otfsmoke.log 2>&1
echo "EXIT=$?" >> logs/otfsmoke.log
touch logs/OTFSMOKE_DONE
