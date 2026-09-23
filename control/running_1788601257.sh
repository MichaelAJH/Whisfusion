cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
$PY - > logs/decode_check.log 2>&1 <<'PYEOF'
import glob, random, torchaudio
try:
    import soundfile; print("soundfile available:", soundfile.__version__)
except Exception as e: print("soundfile:", e)
print("torchaudio:", torchaudio.__version__, "backends:", torchaudio.list_audio_backends())
R="/tmp/wf_data"
dirs={"train-other-500":f"{R}/LibriSpeech/train-other-500","dev-clean":f"{R}/LibriSpeech/dev-clean",
      "dev-other":f"{R}/LibriSpeech/dev-other","test-clean":f"{R}/LibriSpeech/test-clean",
      "test-other":f"{R}/LibriSpeech/test-other"}
for n,d in dirs.items():
    fl=glob.glob(f"{d}/**/*.flac",recursive=True); random.seed(1); s=random.sample(fl,10)
    ok=0; srs=set()
    for f in s:
        try:
            w,sr=torchaudio.load(f); assert w.numel()>0; ok+=1; srs.add(sr)
        except Exception as e: print("  BAD",f,str(e)[:60])
    print(f"{n:18s} decoded {ok}/10 OK  sr={srs}")
print("DECODE CHECK DONE")
PYEOF
touch logs/DECODE_CHECK_DONE
