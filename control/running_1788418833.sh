cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
rm -f logs/inspection.json
$PY src/evaluation/inspect_whisfusion.py \
  --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path pretrained_models/mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors \
  --adapter_path out/whisfusion_stage2_decoder.pt \
  --out logs/inspection.json --max_files 90 --dump_topk_first 10 > logs/inspect_run.log 2>&1
if [ -s logs/inspection.json ]; then touch logs/INSPECT_DONE; else touch logs/INSPECT_FAILED; fi
