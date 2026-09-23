cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
for N in 0 1 2 3; do cp -n models_stage11/ctc_960h_ep${N}.pt /tmp/wf_data/ctc_960h_ep${N}.pt; done
: > logs/select960.log
$PY -B -u src/evaluation/eval_select.py \
  --ckpts ep0:/tmp/wf_data/ctc_960h_ep0.pt,ep1:/tmp/wf_data/ctc_960h_ep1.pt,ep2:/tmp/wf_data/ctc_960h_ep2.pt,ep3:/tmp/wf_data/ctc_960h_ep3.pt \
  --dev_files 80 --test_files 200 >> logs/select960.log 2>&1
echo "EXIT=$?" >> logs/select960.log
touch logs/SELECT960_DONE
