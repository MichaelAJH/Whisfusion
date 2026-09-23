cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/rt0.log
$PY -u src/evaluation/zerostep_roundtrip.py >> logs/rt0.log 2>&1
echo "=== eval rt0.pt (zero-step round-trip) ===" >> logs/rt0.log
$PY -u src/evaluation/inspect_whisfusion.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/rt0.pt \
  --out logs/inspect_rt0.json --max_files 20 --dump_topk_first 0 >> logs/rt0.log 2>&1
touch logs/RT0_DONE
