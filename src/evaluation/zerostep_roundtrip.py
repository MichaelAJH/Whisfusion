"""Zero-step round-trip: load base+ckpt as training does (bf16-mixed + fabric.setup),
save with NO training, eval. Isolates save/precision from training drift."""
import sys, torch
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import lightning as L
from lit_gpt.diffmodel import TransEncoder, Config
from safetensors.torch import load_file
torch.set_float32_matmul_precision('high')
fabric = L.Fabric(accelerator="cuda", devices=1, precision="bf16-mixed")
config = Config.from_name("Diff_LLaMA_170M")
with fabric.init_module(empty_init=False):
    model = TransEncoder(config)
base = load_file("/tmp/wf_data/base.safetensors", device="cpu")
over = torch.load("/tmp/wf_data/ckpt.pt", map_location="cpu", weights_only=False)
if isinstance(over, dict) and "state_dict" in over: over = over["state_dict"]
sd = dict(base); sd.update(over)
missing, unexpected = model.load_state_dict(sd, strict=False)
print("after load: missing", len(missing), "unexpected", len(unexpected), flush=True)
model = fabric.setup(model)
out = model.state_dict()
print("saved state_dict keys:", len(out), "sample dtype:", next(iter(out.values())).dtype, flush=True)
for k in ["lm_head.weight","transformer.h.0.attn.attn.weight","transformer.h.0.cross_attn.kv_proj.weight"]:
    kk = k if k in out else next((x for x in out if x.endswith(k)), None)
    a = over[k].float(); b = out[kk].float().cpu()
    print(f"  {k[:45]:45s} savedkey={kk[:30]} meanabsdiff={(a-b).abs().mean().item():.6e} ck_norm={a.norm():.3f} saved_norm={b.norm():.3f}", flush=True)
fabric.save(Path("/tmp/wf_data/rt0.pt"), model.state_dict())
print("saved /tmp/wf_data/rt0.pt", flush=True)
