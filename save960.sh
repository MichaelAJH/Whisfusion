#!/bin/bash
# Save EVERY epoch checkpoint (paper run) + best by dev-clean val; exit on CTC960_DONE.
W=/home/rintern18/PE-experiments/whisfusion; M=$W/models_stage11
best=999
while [ ! -f $W/logs/CTC960_DONE ]; do
  line=$(grep "== epoch" $W/logs/ctc960.log 2>/dev/null | tail -1)
  n=$(echo "$line" | grep -oE "epoch [0-9]+" | grep -oE "[0-9]+")
  wer=$(echo "$line" | grep -oE "WER [0-9.]+" | grep -oE "[0-9.]+")
  if [ -n "$n" ] && [ ! -f $M/ctc_960h_ep${n}.pt ]; then
    cp $M/ctc_960h.pt $M/ctc_960h_ep${n}.pt 2>/dev/null && echo "saved epoch $n (dev-clean val $wer)"
  fi
  if [ -n "$wer" ] && awk "BEGIN{exit !($wer < $best)}"; then best=$wer; cp $M/ctc_960h.pt $M/ctc_960h_best.pt 2>/dev/null; fi
  sleep 80
done
line=$(grep "== epoch" $W/logs/ctc960.log 2>/dev/null | tail -1)
n=$(echo "$line" | grep -oE "epoch [0-9]+" | grep -oE "[0-9]+")
[ -n "$n" ] && [ ! -f $M/ctc_960h_ep${n}.pt ] && cp $M/ctc_960h.pt $M/ctc_960h_ep${n}.pt 2>/dev/null
echo "SAVER DONE. checkpoints + val trajectory:"
ls -la $M/ctc_960h*.pt 2>/dev/null
grep "val WER" $W/logs/ctc960.log 2>/dev/null
