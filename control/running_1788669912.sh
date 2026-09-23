cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/fillereval.log
for DS in test-clean test-other; do
  echo "=== NEW noisy-filler + 960h CTC on $DS (n=200) ===" >> logs/fillereval.log
  $PY -B -u src/evaluation/cardinality_decode_eval.py --data_path /tmp/wf_data/LibriSpeech/$DS \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads_960.pt --ctc_head /tmp/wf_data/ctc_960h_ep1.pt \
    --out logs/fillereval_$DS.json --max_files 200 --guard 0.5 --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep SUMMARY >> logs/fillereval.log
done
touch logs/FILLEREVAL_DONE
