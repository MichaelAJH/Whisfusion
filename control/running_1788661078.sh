cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
cp -n models_stage11/ctc_460h_ep6.pt /tmp/wf_data/ctc_460h_ep6.pt 2>/dev/null
: > logs/fair.log
for DS in test-clean test-other; do
  echo "=== 460h ep6 on $DS (n=200) ===" >> logs/fair.log
  $PY -B -u src/evaluation/cardinality_decode_eval.py --data_path /tmp/wf_data/LibriSpeech/$DS \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_460h_ep6.pt \
    --out logs/fair_460_$DS.json --max_files 200 --guard 0.5 --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep SUMMARY >> logs/fair.log
done
touch logs/FAIR_DONE
