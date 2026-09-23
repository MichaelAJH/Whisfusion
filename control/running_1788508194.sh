cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/seq.log
echo "=== TRAIN BiLSTM seq head (10k x3) ===" >> logs/seq.log
$PY -u -m src.training.train_seq_head --train_dir /tmp/wf_data/tc100_full \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
  --out /tmp/wf_data/seq_head.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/seq_head.pt \
  --epochs 3 --max_files 10000 --pos_weight 3.0 --lr 8e-4 --log_every 1500 >> logs/seq.log 2>&1
for T in 0.5 0.7; do
  echo "=== EVAL seq+mbr_multi thresh $T ===" >> logs/seq.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
    --seq_ckpt /tmp/wf_data/seq_head.pt \
    --out logs/seq_eval_$T.json --max_files 40 --guard 0.5 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY" >> logs/seq.log
done
touch logs/SEQ_DONE
