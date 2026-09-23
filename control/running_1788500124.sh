cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/fusion.log
echo "=== TRAIN fusion head (8k utt x3) ===" >> logs/fusion.log
$PY -u -m src.training.train_fusion_head --train_dir /tmp/wf_data/tc100_full \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
  --out /tmp/wf_data/fusion_head.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/fusion_head.pt \
  --epochs 3 --max_files 8000 --pos_weight 3.0 --lr 1e-3 --log_every 1000 >> logs/fusion.log 2>&1
for T in 0.4 0.6 0.8; do
  echo "=== EVAL fusion thresh $T ===" >> logs/fusion.log
  $PY -u src/evaluation/cardinality_decode_eval.py --data_path data/raw/LibriSpeech/test-clean \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads.pt --ctc_head /tmp/wf_data/ctc_head_100h_best.pt \
    --fusion_ckpt /tmp/wf_data/fusion_head.pt \
    --out logs/fusion_eval_$T.json --max_files 40 --guard 0.5 --del_thresh $T --ins_thresh $T 2>&1 | grep -E "SUMMARY" >> logs/fusion.log
done
touch logs/FUSION_DONE
