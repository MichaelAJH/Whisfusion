cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/devenc.log
$PY -u -m src.data.encode_features --audio_dir /tmp/wf_data/LibriSpeech/dev-clean \
  --out_dir /tmp/wf_data/dev_clean_feats --base_model_path /tmp/wf_data/base.safetensors \
  --adapter_path /tmp/wf_data/ckpt.pt >> logs/devenc.log 2>&1
echo "dev_clean_feats: $(ls /tmp/wf_data/dev_clean_feats/*.pt 2>/dev/null | wc -l)" >> logs/devenc.log
touch logs/DEVENC_DONE
