"""Stage-11 460h final selection: rank each saved CTC checkpoint on held-out dev-clean/dev-other
(representative, not the leaked tc100_val), pick the best by mean MBR, then report that winner on
test-clean/test-other. Runs cardinality_decode_eval as a subprocess per (ckpt, dataset)."""
import argparse, json, subprocess, sys
from pathlib import Path

PY = "/home/rintern18/PE-experiments/fracpos-week1/.venv-gpu/bin/python"
ROOT = "/home/rintern18/PE-experiments/whisfusion"
BASE = "/tmp/wf_data/base.safetensors"; ADAPT = "/tmp/wf_data/ckpt.pt"; LORA = "/tmp/wf_data/lora_heads.pt"
DATASETS = {
    "dev-clean": "/tmp/wf_data/LibriSpeech/dev-clean",
    "dev-other": "/tmp/wf_data/LibriSpeech/dev-other",
    "test-clean": "/tmp/wf_data/LibriSpeech/test-clean",
    "test-other": "/tmp/wf_data/LibriSpeech/test-other",
}


def run_eval(ctc, data_path, out, max_files):
    cmd = [PY, "src/evaluation/cardinality_decode_eval.py", "--data_path", data_path,
           "--base_model_path", BASE, "--adapter_path", ADAPT, "--lora_ckpt", LORA,
           "--ctc_head", ctc, "--out", out, "--max_files", str(max_files),
           "--guard", "0.5", "--del_thresh", "0.6", "--ins_thresh", "0.6"]
    subprocess.run(cmd, cwd=ROOT, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        return json.load(open(f"{ROOT}/{out}"))["summary"]
    except Exception as e:
        return {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="comma-sep name:path pairs")
    ap.add_argument("--dev_files", type=int, default=80); ap.add_argument("--test_files", type=int, default=120)
    a = ap.parse_args()
    ckpts = dict(kv.split(":") for kv in a.ckpts.split(","))
    print("=== DEV ranking (mean MBR over dev-clean + dev-other) ===", flush=True)
    dev_rows = {}
    for name, ck in ckpts.items():
        dc = run_eval(ck, DATASETS["dev-clean"], f"logs/sel_{name}_devclean.json", a.dev_files)
        do = run_eval(ck, DATASETS["dev-other"], f"logs/sel_{name}_devother.json", a.dev_files)
        mbr_c, mbr_o = dc.get("mbr", 999), do.get("mbr", 999)
        nat_c, nat_o = dc.get("native", 999), do.get("native", 999)
        mean_mbr = (mbr_c + mbr_o) / 2
        dev_rows[name] = mean_mbr
        print(f"  {name}: dev-clean native={nat_c} mbr={mbr_c} | dev-other native={nat_o} mbr={mbr_o} | mean_mbr={mean_mbr:.2f}", flush=True)
    best = min(dev_rows, key=dev_rows.get)
    print(f"\n=== BEST by dev mean-MBR: {best} ({dev_rows[best]:.2f}) ===", flush=True)
    print("=== FINAL on test-clean + test-other ===", flush=True)
    for ds in ("test-clean", "test-other"):
        s = run_eval(ckpts[best], DATASETS[ds], f"logs/sel_BEST_{ds}.json", a.test_files)
        print(f"  [{best}] {ds}: native={s.get('native')} ctc={s.get('ctc')} mbr={s.get('mbr')} oracle={s.get('oracle')} (n={s.get('n')})", flush=True)
    print("SELECT_DONE", flush=True)


if __name__ == "__main__":
    main()
