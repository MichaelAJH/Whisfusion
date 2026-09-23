cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
rm -rf data/processed/smoke_train data/processed/smoke_val
$PY -m src.data.preprocess_audio --source_dir data/raw/LibriSpeech/test-clean/1320 --output_dir data/processed/smoke_train --model_name openai/whisper-small > logs/prep_run.log 2>&1
$PY -m src.data.preprocess_audio --source_dir data/raw/LibriSpeech/test-clean/260 --output_dir data/processed/smoke_val --model_name openai/whisper-small >> logs/prep_run.log 2>&1
tr=$(find data/processed/smoke_train -name '*.pt' | wc -l); va=$(find data/processed/smoke_val -name '*.pt' | wc -l)
echo "prep: train=$tr val=$va" >> logs/prep_run.log
[ "$tr" -gt 0 ] && [ "$va" -gt 0 ] && touch logs/PREP_DONE || touch logs/PREP_FAILED
