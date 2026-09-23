"""Stage-11 adaptive-cardinality JOINT training: zero-init LoRA on the decoder + edit heads,
trained together. L_edit (del/ins CE on LoRA-shaped hidden states) pushes the LoRA to make
representations edit-predictive -- attacking the placement wall (Finding 3). L_fill (masked-GT
diffusion CE, high mask ratio to match inference) keeps the LoRA decoder's generation intact so
it does not drift (Finding 1). Base frozen; only LoRA + heads train."""
from __future__ import annotations
import argparse, random, time
from pathlib import Path
import torch, torch.nn as nn
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark
from training.train_cardinality_head import (
    EditHeads, attach_hidden_hook, native_decode, content_ids, oracle_labels,
    conf_margin, make_feats, K)
from training.lora_inject import inject_lora, lora_state_dict, load_lora_state


def masked_gt_canvas(gt_ids, mask, bos, pad, dev, seq=256, lo=0.7, hi=1.0):
    ids = [bos] + list(gt_ids[:seq - 1])
    L = len(ids)
    ids = ids + [pad] * (seq - L)
    canvas = torch.tensor(ids, dtype=torch.long, device=dev)
    r = lo + (hi - lo) * torch.rand(())
    mi = torch.rand(seq, device=dev) < r
    mi[0] = False
    for i in range(L, seq):
        mi[i] = False  # don't supervise pad region
    noisy = canvas.clone(); noisy[mi] = mask
    return noisy.unsqueeze(0), canvas, mi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--base_model_path", required=True)
    ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--out", default="/tmp/wf_data/lora_heads.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--pos_weight", type=float, default=3.0)
    ap.add_argument("--lambda_fill", type=float, default=2.0)
    ap.add_argument("--grad_clip", type=float, default=0.5)
    ap.add_argument("--max_files", type=int, default=10**9)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--mirror", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per_dir_files", type=int, default=0, help="if >0, cap utts per train_dir (balance)")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()

    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(1)
    model = b.model; config = b.config; tok = b.tokenizer; dev = b.device
    mask = config.padded_vocab_size; pad = tok.pad_token_id; bos = tok.bos_token_id or 0
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params = inject_lora(model, r=a.r, alpha=a.alpha)
    model.to(dev)
    heads = EditHeads(d=config.n_embd).to(dev)
    store = attach_hidden_hook(model)
    opt = torch.optim.AdamW(list(heads.parameters()) + lora_params, lr=a.lr, weight_decay=1e-4)
    del_w = torch.tensor([1.0, a.pos_weight], device=dev)
    ins_w = torch.tensor([1.0] + [a.pos_weight] * K, device=dev)

    random.seed(a.seed); torch.manual_seed(a.seed)
    files = []
    for d in a.train_dir.split(","):
        df = sorted(Path(d).rglob("*.pt"))
        if a.per_dir_files > 0:
            df = df[:a.per_dir_files]
        files += df
    files = files[:a.max_files]
    n_lora = sum(p.numel() for p in lora_params)
    step = 0; start_epoch = 0
    if a.resume:
        rk = torch.load(a.resume, map_location=dev, weights_only=False)
        load_lora_state(model, rk["lora"]); heads.load_state_dict(rk["heads"])
        if "opt" in rk:
            opt.load_state_dict(rk["opt"])
        start_epoch = rk.get("epoch", 0); step = rk.get("global_step", 0)
        try:
            random.setstate(rk["py_rng"]); torch.set_rng_state(rk["torch_rng"].cpu())
        except Exception as e:
            print(f"[rng restore warn {e}]", flush=True)
        print(f"RESUMED from {a.resume}: epoch {start_epoch} step {step}", flush=True)
    print(f"train {len(files)} files, epochs {start_epoch}->{a.epochs} | LoRA r={a.r} params={n_lora} | lr {a.lr} lam_fill {a.lambda_fill} seed {a.seed}", flush=True)
    t0 = time.time()
    for ep in range(start_epoch, a.epochs):
        rd = ri = rf = rn = 0.0
        ep_files = files[:]
        random.Random(a.seed * 1000 + ep).shuffle(ep_files)
        for fp in ep_files:
            try:
                rec = torch.load(fp, map_location="cpu", weights_only=False)
                cond = rec["hidden_states"].to(dev).to(torch.bfloat16).unsqueeze(0)
                gt = rec["transcript"]
            except Exception:
                continue
            gt_ids = tok.encode(gt, add_special_tokens=False)
            if not gt_ids:
                continue
            canvas = native_decode(model, cond, config, tok)  # no-grad inside
            hyp_ids = content_ids(canvas, tok, mask)
            if not hyp_ids:
                continue
            dele, ins = oracle_labels(hyp_ids, gt_ids)
            L = len(hyp_ids)
            # --- L_edit: grad forward over hyp canvas ---
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(idx=canvas.unsqueeze(0), condition=cond)
            h_all = store["h"][0].float()
            conf, marg = conf_margin(model, h_all)
            feats = make_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L])
            dl, il = heads(feats)
            loss_d = nn.functional.cross_entropy(dl, torch.tensor(dele, device=dev), weight=del_w)
            loss_i = nn.functional.cross_entropy(il, torch.tensor(ins, device=dev), weight=ins_w)
            # --- L_fill: grad forward over masked GT ---
            noisy, tgt, mi = masked_gt_canvas(gt_ids, mask, bos, pad, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(idx=noisy, condition=cond)
            if mi.any():
                loss_f = nn.functional.cross_entropy(logits[0][mi].float(), tgt[mi])
            else:
                loss_f = torch.zeros((), device=dev)
            loss = loss_d + loss_i + a.lambda_fill * loss_f
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(heads.parameters()) + lora_params, a.grad_clip)
            opt.step()
            rd += loss_d.item(); ri += loss_i.item(); rf += loss_f.item(); rn += 1; step += 1
            if step % a.log_every == 0:
                print(f"ep{ep} step{step} L_del={rd/rn:.3f} L_ins={ri/rn:.3f} L_fill={rf/rn:.3f} "
                      f"({rn:.0f}ex {time.time()-t0:.0f}s)", flush=True)
                rd = ri = rf = rn = 0.0
        ck = {"lora": lora_state_dict(model), "heads": heads.state_dict(),
              "K": K, "d": config.n_embd, "r": a.r, "alpha": a.alpha,
              "opt": opt.state_dict(), "epoch": ep + 1, "global_step": step, "seed": a.seed,
              "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}
        torch.save(ck, a.out)
        if a.mirror:
            Path(a.mirror).parent.mkdir(parents=True, exist_ok=True)
            try: torch.save(ck, a.mirror)
            except Exception as e: print(f"[mirror {e}]", flush=True)
        print(f"== epoch {ep} saved {a.out} ==", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
