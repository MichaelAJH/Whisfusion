cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/noisyenc.log
$PY -B -u -m src.data.encode_features --audio_dir /tmp/wf_data/LibriSpeech/train-other-500 \
  --out_dir /tmp/wf_data/other500_feats --base_model_path /tmp/wf_data/base.safetensors \
  --adapter_path /tmp/wf_data/ckpt.pt --limit 12000 >> logs/noisyenc.log 2>&1
echo "other500_feats: $(ls /tmp/wf_data/other500_feats/*.pt 2>/dev/null | wc -l)" >> logs/noisyenc.log
touch logs/NOISYENC_DONE
