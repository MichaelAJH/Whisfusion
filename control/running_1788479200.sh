cd /home/rintern18/PE-experiments/whisfusion
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
$PY - <<'PYEOF' > logs/ptcheck.log 2>&1
import torch, glob
f=sorted(glob.glob("/tmp/wf_data/tc100_train/*/*.pt"))[0]
r=torch.load(f, map_location="cpu", weights_only=False)
print("keys:", list(r.keys()))
print("hidden_states shape:", r["hidden_states"].shape, r["hidden_states"].dtype)
print("transcript:", repr(r["transcript"])[:80])
PYEOF
touch logs/PT_DONE
