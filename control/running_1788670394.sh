cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
: > logs/lora960b.log
$PY -B -u -m src.training.train_cardinality_lora \
  --train_dir /tmp/wf_data/tc100_full,/tmp/wf_data/other500_feats --per_dir_files 2400 \
  --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
  --out /tmp/wf_data/lora_heads_960b.pt --mirror /home/rintern18/PE-experiments/whisfusion/models_stage11/lora_heads_960b.pt \
  --epochs 1 --lr 1e-4 --r 16 --alpha 32 --pos_weight 3.0 --lambda_fill 2.0 --grad_clip 0.5 --seed 42 --log_every 800 >> logs/lora960b.log 2>&1
echo "TRAIN_EXIT=$?" >> logs/lora960b.log
for DS in test-clean test-other; do
  echo "=== step-matched mixed filler on $DS (n=150) ===" >> logs/lora960b.log
  $PY -B -u src/evaluation/cardinality_decode_eval.py --data_path /tmp/wf_data/LibriSpeech/$DS \
    --base_model_path /tmp/wf_data/base.safetensors --adapter_path /tmp/wf_data/ckpt.pt \
    --lora_ckpt /tmp/wf_data/lora_heads_960b.pt --ctc_head /tmp/wf_data/ctc_960h_ep1.pt \
    --out logs/lora960b_$DS.json --max_files 150 --guard 0.5 --del_thresh 0.6 --ins_thresh 0.6 2>&1 | grep SUMMARY >> logs/lora960b.log
done
touch logs/LORA960B_DONE
