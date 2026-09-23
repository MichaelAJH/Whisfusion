cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data; : > logs/diag.log
echo "=== staging final model to node-local ===" >> logs/diag.log
cp -n out/whisfusion_stage2_decoder.pt $LOCAL/final.pt 2>>logs/diag.log
ls -la $LOCAL/ckpt.pt $LOCAL/final.pt >> logs/diag.log 2>&1
echo "=== EVAL A: base + ckpt.pt (the warm-start source) ===" >> logs/diag.log
$PY -u src/evaluation/inspect_whisfusion.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path $LOCAL/base.safetensors --adapter_path $LOCAL/ckpt.pt \
  --out logs/inspect_ckpt.json --max_files 20 --dump_topk_first 0 >> logs/diag.log 2>&1
echo "=== EVAL B: base + final (whisfusion_stage2_decoder.pt) ===" >> logs/diag.log
$PY -u src/evaluation/inspect_whisfusion.py --data_path data/raw/LibriSpeech/test-clean \
  --base_model_path $LOCAL/base.safetensors --adapter_path $LOCAL/final.pt \
  --out logs/inspect_final.json --max_files 20 --dump_topk_first 0 >> logs/diag.log 2>&1
touch logs/DIAG_DONE
