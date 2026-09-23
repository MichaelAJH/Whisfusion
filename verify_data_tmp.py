import glob, random
from pathlib import Path
R="/tmp/wf_data"
sets={
 "train-clean-100":f"{R}/audio_tc100",
 "train-clean-360":f"{R}/LibriSpeech/train-clean-360",
 "train-other-500":f"{R}/LibriSpeech/train-other-500",
 "dev-clean":f"{R}/LibriSpeech/dev-clean",
 "dev-other":f"{R}/LibriSpeech/dev-other",
 "test-clean":f"{R}/LibriSpeech/test-clean",
 "test-other":f"{R}/LibriSpeech/test-other",
}
canon={"train-clean-100":28539,"train-clean-360":104014,"train-other-500":148688,
 "dev-clean":2703,"dev-other":2864,"test-clean":2620,"test-other":2939}
spk={}; utt={}; ok=True
print("=== A. counts vs canonical + trans coverage ===")
for n,d in sets.items():
    fl=sorted(glob.glob(f"{d}/**/*.flac",recursive=True))
    spk[n]=set(Path(f).stem.split("-")[0] for f in fl)
    utt[n]=set(Path(f).stem for f in fl)
    miss=0; tcache={}
    for f in fl:
        p=Path(f); t=p.parent/("-".join(p.stem.split("-")[:2])+".trans.txt")
        if t not in tcache:
            dd={}
            try:
                for line in t.read_text().splitlines():
                    k,_,v=line.partition(" "); dd[k]=v
            except: pass
            tcache[t]=dd
        if p.stem not in tcache[t]: miss+=1
    tag="OK" if len(fl)==canon[n] else "MISMATCH!"
    if len(fl)!=canon[n] or miss>0: ok=False
    print(f"  {n:18s} flac={len(fl):6d} canonical={canon[n]:6d} {tag}  speakers={len(spk[n])}  missing_GT={miss}")
print("=== B. corruption spot-check (decode 3 random flac per set) ===")
import torchaudio
for n,d in sets.items():
    fl=glob.glob(f"{d}/**/*.flac",recursive=True); random.seed(0); s=random.sample(fl,min(3,len(fl)))
    bad=0
    for f in s:
        try:
            w,sr=torchaudio.load(f); assert w.numel()>0
        except Exception as e: bad+=1; print(f"    BAD {f}: {e}")
    print(f"  {n:18s} decoded {len(s)-bad}/{len(s)} OK")
print("=== C. LEAKAGE: speaker & utterance overlap TRAIN vs DEV/TEST ===")
train_spk=spk["train-clean-100"]|spk["train-clean-360"]|spk["train-other-500"]
train_utt=utt["train-clean-100"]|utt["train-clean-360"]|utt["train-other-500"]
for ev in ["dev-clean","dev-other","test-clean","test-other"]:
    so=train_spk & spk[ev]; uo=train_utt & utt[ev]
    flag="LEAK!" if (so or uo) else "clean"
    if so or uo: ok=False
    print(f"  train vs {ev:11s}: shared_speakers={len(so)} shared_utts={len(uo)}  [{flag}]")
print("=== D. internal train disjointness ===")
a,b,c=utt["train-clean-100"],utt["train-clean-360"],utt["train-other-500"]
print(f"  100&360={len(a&b)} 100&500={len(a&c)} 360&500={len(b&c)} (expect 0)")
print("\nRESULT:", "ALL CHECKS PASSED" if ok else "*** PROBLEMS FOUND ***")
