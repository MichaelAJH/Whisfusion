"""Stage-11 placement head design B: a SEQUENCE-CONTEXT detector. The prior heads were
per-position linear (context-blind -> overfit, stalled at parity). A BiLSTM reads the whole
hypothesis at once, so it can spot inconsistent subword segmentation from neighbors, fusing the
decoder's own uncertainty (hidden + conf/margin) with the CTC cardinality suggestion. Dropout
regularizes against the fusion head's overfit. GT-supervised; LoRA + CTC frozen."""
from __future__ import annotations
import argparse, time
from pathlib import Path
import torch, torch.nn as nn, sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark
from training.train_cardinality_head import (
    attach_hidden_hook, native_decode, content_ids, oracle_labels, conf_margin, K)
from training.train_fusion_head import fusion_feats
from training.lora_inject import inject_lora, load_lora_state
from training.train_ctc_head import make_head as make_ctc_head, ctc_greedy


class SeqHead(nn.Module):
    def __init__(self, d=768, k=K, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.din = d + 4
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(self.din, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.del_head = nn.Linear(2 * hidden, 2)
        self.ins_head = nn.Linear(2 * hidden, k + 1)

    def forward(self, feats):            # feats: (L, din)
        h, _ = self.lstm(self.drop(feats).unsqueeze(0))
        h = self.drop(h[0])
        return self.del_head(h), self.ins_head(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--base_model_path", required=True); ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--lora_ckpt", required=True); ap.add_argument("--ctc_head", required=True)
    ap.add_argument("--out", default="/tmp/wf_data/seq_head.pt"); ap.add_argument("--mirror", default=None)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--pos_weight", type=float, default=3.0)
    ap.add_argument("--max_files", type=int, default=10**9); ap.add_argument("--log_every", type=int, default=1000)
    a = ap.parse_args()
    b = WhisfusionBenchmark(a.base_model_path, a.adapter_path); b.warmup(1)
    model = b.model; config = b.config; tok = b.tokenizer; dev = b.device; mask = config.padded_vocab_size
    for p in model.parameters(): p.requires_grad_(False)
    lc = torch.load(a.lora_ckpt, map_location="cpu", weights_only=False)
    inject_lora(model, r=lc["r"], alpha=lc["alpha"]); model.to(dev); load_lora_state(model, lc["lora"])
    model.eval(); store = attach_hidden_hook(model)
    cc = torch.load(a.ctc_head, map_location="cpu", weights_only=False)
    ctc = make_ctc_head(cc.get("arch", "conv"), cc["hidden"]).to(dev); ctc.load_state_dict(cc["state_dict"]); ctc.eval()
    heads = SeqHead(d=config.n_embd).to(dev)
    opt = torch.optim.AdamW(heads.parameters(), lr=a.lr, weight_decay=1e-4)
    del_w = torch.tensor([1.0, a.pos_weight], device=dev); ins_w = torch.tensor([1.0] + [a.pos_weight] * K, device=dev)
    files = sorted(Path(a.train_dir).rglob("*.pt"))[:a.max_files]
    print(f"seq-head train {len(files)} files x{a.epochs}ep lr {a.lr}", flush=True)
    step = 0; t0 = time.time()
    for ep in range(a.epochs):
        rd = ri = rn = 0.0
        for fp in files:
            try:
                rec = torch.load(fp, map_location="cpu", weights_only=False)
                cond = rec["hidden_states"].to(dev).to(torch.bfloat16).unsqueeze(0); gt = rec["transcript"]
            except Exception:
                continue
            gt_ids = tok.encode(gt, add_special_tokens=False)
            if not gt_ids: continue
            canvas = native_decode(model, cond, config, tok)
            hyp_ids = content_ids(canvas, tok, mask)
            if not hyp_ids: continue
            with torch.no_grad():
                ctc_ids = ctc_greedy(ctc(cond[0].float()))
            ctc_del, ctc_ins = oracle_labels(hyp_ids, ctc_ids)
            tgt_del, tgt_ins = oracle_labels(hyp_ids, gt_ids)
            L = len(hyp_ids)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(idx=canvas.unsqueeze(0), condition=cond)
            h_all = store["h"][0].float(); conf, marg = conf_margin(model, h_all)
            feats = fusion_feats(h_all[1:1 + L], conf[1:1 + L], marg[1:1 + L], ctc_del, ctc_ins, dev)
            dl, il = heads(feats)
            loss_d = nn.functional.cross_entropy(dl, torch.tensor(tgt_del, device=dev), weight=del_w)
            loss_i = nn.functional.cross_entropy(il, torch.tensor(tgt_ins, device=dev), weight=ins_w)
            loss = loss_d + loss_i
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 1.0); opt.step()
            rd += loss_d.item(); ri += loss_i.item(); rn += 1; step += 1
            if step % a.log_every == 0:
                print(f"ep{ep} step{step} L_del={rd/rn:.3f} L_ins={ri/rn:.3f} ({rn:.0f}ex {time.time()-t0:.0f}s)", flush=True)
                rd = ri = rn = 0.0
        ck = {"state_dict": heads.state_dict(), "d": config.n_embd, "K": K}
        torch.save(ck, a.out)
        if a.mirror:
            Path(a.mirror).parent.mkdir(parents=True, exist_ok=True)
            try: torch.save(ck, a.mirror)
            except Exception as e: print(f"[mirror {e}]", flush=True)
        print(f"== epoch {ep} saved ==", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
