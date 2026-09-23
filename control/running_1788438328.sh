cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data; rm -rf $LOCAL; mkdir -p $LOCAL/tc100_train $LOCAL/tc100_val
: > logs/prep_tc100.log
SPK=$(ls data/raw/LibriSpeech/train-clean-100 | head -18)
i=0
for s in $SPK; do
  if [ $i -lt 15 ]; then out=$LOCAL/tc100_train; else out=$LOCAL/tc100_val; fi
  echo "=== speaker $s -> $(basename $out) ===" >> logs/prep_tc100.log
  $PY -u -m src.data.preprocess_audio --source_dir data/raw/LibriSpeech/train-clean-100/$s --output_dir $out --model_name openai/whisper-small >> logs/prep_tc100.log 2>&1
  i=$((i+1))
done
tr=$(find $LOCAL/tc100_train -name '*.pt'|wc -l); va=$(find $LOCAL/tc100_val -name '*.pt'|wc -l)
echo "PREP tc100: train=$tr val=$va" >> logs/prep_tc100.log
[ "$tr" -gt 500 ] && [ "$va" -gt 50 ] && touch logs/PREP_TC100_DONE || touch logs/PREP_TC100_FAILED
