"""Stage-11: is the long-audio ceiling the Whisper 30s encoder window? For concatenated
clips >30s, compare (a) whole-clip decode (encoder truncates to 30s) vs (b) 30s-chunked
decode (each chunk encoded+decoded, hyps joined). If chunking recovers WER, the long-form
limit is the encoder window (chunking fix), not the decoder — no retrain needed for long-form.
"""
from __future__ import annotations
import argparse, json, math, re, sys
from collections import defaultdict
from pathlib import Path
import jiwer, torch, torchaudio
sys.path.append(str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_whisfusion import WhisfusionBenchmark

def norm(t): return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())

@torch.no_grad()
def decode(bench, audio_np):
    dev = bench.device; mask = bench.config.padded_vocab_size; pad = bench.tokenizer.pad_token_id
    bos = bench.tokenizer.bos_token_id or 0; seq = 256; n_cand=15; sched=(1.0,0.9,0.85,0.8)
    feats = bench.whisper_processor(audio_np, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
    cond = bench.whisper_encoder(feats).last_hidden_state.to(torch.bfloat16)
    cur = torch.full((n_cand, seq), mask, dtype=torch.long, device=dev); cur[:,0]=bos
    c = cond.expand(n_cand,-1,-1); fc=None
    for step in range(4):
        r=sched[step]; mi=torch.rand(n_cand,seq,device=dev)<r; mi[:,0]=False
        masked=cur.clone(); masked[mi]=mask
        with torch.autocast("cuda", dtype=torch.bfloat16): logits=bench.model(idx=masked,condition=c)
        if step==3: probs=logits.float().softmax(-1); fc,pred=probs.max(-1)
        else: pred=torch.argmax(logits,-1)
        cur=torch.where(mi,pred,masked)
    valid=(cur!=pad).float(); avg=(fc*valid).sum(1)/valid.sum(1).clamp(min=1); best=int(avg.argmax())
    return bench.tokenizer.decode(cur[best].tolist(), skip_special_tokens=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_path",required=True); ap.add_argument("--base_model_path",required=True)
    ap.add_argument("--adapter_path",required=True); ap.add_argument("--out",default="chunk.json")
    ap.add_argument("--groups",type=int,default=10)
    a=ap.parse_args()
    b=WhisfusionBenchmark(a.base_model_path,a.adapter_path); b.warmup(2)
    files=sorted(Path(a.data_path).rglob("*.flac"))
    groups=defaultdict(list)
    for f in files: groups[(f.parent.parent.name,f.parent.name)].append(f)
    gkeys=[k for k in sorted(groups) if len(groups[k])>=8][:a.groups]
    sil=torch.zeros(int(0.3*16000)); rows=[]
    for gk in gkeys:
        gf=sorted(groups[gk])[:8]
        wavs=[]; gts=[]; ok=True
        for f in gf:
            try: w,sr=torchaudio.load(f)
            except Exception: ok=False; break
            if sr!=16000: w=torchaudio.transforms.Resample(sr,16000)(w)
            if w.shape[0]>1: w=w.mean(0,keepdim=True)
            g=b.get_ground_truth(f)
            if not g: ok=False; break
            wavs.append(w.squeeze()); gts.append(g)
        if not ok: continue
        audio=torch.cat([x for pair in zip(wavs,[sil]*len(wavs)) for x in pair])
        dur=len(audio)/16000; gt=" ".join(gts)
        whole=decode(b, audio.numpy())
        # 30s chunking
        step=int(30*16000); chunks=[audio[i:i+step] for i in range(0,len(audio),step)]
        chunk_hyps=[decode(b, ch.numpy()) for ch in chunks if len(ch)>16000]
        chunked=" ".join(chunk_hyps)
        wer_whole=jiwer.wer(norm(gt),norm(whole))*100
        wer_chunk=jiwer.wer(norm(gt),norm(chunked))*100
        rows.append({"group":"-".join(gk),"dur_s":round(dur,1),"n_chunks":len(chunks),
                     "wer_whole":round(wer_whole,1),"wer_chunked":round(wer_chunk,1)})
        print(f"{'-'.join(gk)} dur={dur:.0f}s chunks={len(chunks)} WER whole={wer_whole:.1f} chunked={wer_chunk:.1f}",flush=True)
    import numpy as np
    summ={"n":len(rows),"mean_wer_whole":round(float(np.mean([r['wer_whole'] for r in rows])),1),
          "mean_wer_chunked":round(float(np.mean([r['wer_chunked'] for r in rows])),1)}
    Path(a.out).write_text(json.dumps({"summary":summ,"rows":rows},indent=2))
    print("\nSUMMARY:",json.dumps(summ),flush=True)

if __name__=="__main__": main()
