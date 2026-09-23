cd /home/rintern18/PE-experiments/whisfusion
export PYTHONPATH=/home/rintern18/PE-experiments/whisfusion/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python
LOCAL=/tmp/wf_data
$PY - <<'PYEOF' > logs/roundtrip.log 2>&1
import torch
from safetensors.torch import load_file
def sd(p):
    o=torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(o,dict) and "state_dict" in o: o=o["state_dict"]
    return o
base = load_file("/tmp/wf_data/base.safetensors", device="cpu")
ckpt = sd("/tmp/wf_data/ckpt.pt")           # the good warm-start (evals 5.31%)
probe= sd("/tmp/wf_data/probe_model.pt")    # the broken re-saved model (evals 94%)
print("base keys:", len(base), "| ckpt keys:", len(ckpt), "| probe keys:", len(probe))
ck=set(ckpt); pk=set(probe); bk=set(base)
print("keys only in ckpt (missing from probe):", len(ck-pk)); 
for k in list(ck-pk)[:20]: print("   -miss", k)
print("keys only in probe (extra):", len(pk-ck))
for k in list(pk-ck)[:20]: print("   +extra", k)
# common keys: how many differ, and by how much
import math
shared=sorted(ck & pk)
big=[]; zero=0
for k in shared:
    a=ckpt[k].float(); b=probe[k].float()
    if a.shape!=b.shape: big.append((k,"SHAPE",tuple(a.shape),tuple(b.shape))); continue
    d=(a-b).abs().mean().item(); n=b.norm().item()
    if n<1e-8: zero+=1
    if d>1e-4: big.append((k, round(d,5), round(a.norm().item(),3), round(b.norm().item(),3)))
print(f"shared={len(shared)} changed(>1e-4)={len(big)} zeroed_in_probe={zero}")
for t in big[:30]: print("   ~", t)
# is probe just == base for the decoder (i.e. over got dropped)?
dec_like=[k for k in shared if k in base]
same_as_base=sum(1 for k in dec_like if torch.allclose(probe[k].float(), base[k].float(), atol=1e-5))
print(f"shared-with-base keys: {len(dec_like)}, of which probe==base: {same_as_base}")
same_ck_base=sum(1 for k in dec_like if torch.allclose(ckpt[k].float(), base[k].float(), atol=1e-5))
print(f"   for reference ckpt==base on those: {same_ck_base}")
PYEOF
touch logs/RT_DONE
