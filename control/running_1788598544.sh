cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
# stage per-epoch ckpts to node-local
for N in 5 6 7; do cp -n models_stage11/ctc_460h_ep${N}.pt /tmp/wf_data/ctc_460h_ep${N}.pt; done
: > logs/select.log
$PY -u src/evaluation/eval_select.py \
  --ckpts ep5:/tmp/wf_data/ctc_460h_ep5.pt,ep6:/tmp/wf_data/ctc_460h_ep6.pt,ep7:/tmp/wf_data/ctc_460h_ep7.pt \
  --dev_files 80 --test_files 120 >> logs/select.log 2>&1
echo "EXIT=$?" >> logs/select.log
touch logs/SELECT_DONE
