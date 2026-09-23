cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/native_pure.log
for DS in test-clean test-other; do
  $PY -B -u src/evaluation/native_only.py --data_path /tmp/wf_data/LibriSpeech/$DS \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt --max_files 200 >> logs/native_pure.log 2>&1
done
touch logs/NATIVE_DONE
