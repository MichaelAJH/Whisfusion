cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
$PY src/evaluation/decode_ablation.py \
  --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path pretrained_models/mdm_safetensors/mdm-170M-100e18-rsl-0.01.safetensors \
  --adapter_path out/whisfusion_stage2_decoder.pt \
  --out logs/ablation.json --max_files 90 > logs/ablation_run.log 2>&1
[ -s logs/ablation.json ] && touch logs/ABLATION_DONE || touch logs/ABLATION_FAILED
