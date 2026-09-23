cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/encode.log
echo "=== stage audio to node /tmp ===" >> logs/encode.log
mkdir -p /tmp/wf_data/audio_tc100
rsync -a --info=progress2 data/raw/LibriSpeech/train-clean-100/ /tmp/wf_data/audio_tc100/ >> logs/encode.log 2>&1
echo "staged: $(find /tmp/wf_data/audio_tc100 -name '*.flac' | wc -l) flac" >> logs/encode.log
echo "=== encode features ===" >> logs/encode.log
$PY -u -m src.data.encode_features --audio_dir /tmp/wf_data/audio_tc100 --out_dir /tmp/wf_data/tc100_full \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt >> logs/encode.log 2>&1
echo "encoded: $(ls /tmp/wf_data/tc100_full/*.pt 2>/dev/null | wc -l) pt" >> logs/encode.log
df -BG /tmp | tail -1 >> logs/encode.log
touch logs/ENC_DONE
