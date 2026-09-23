cd /home/rintern18/PE-experiments/whisfusion
: > logs/dl.log
echo "=== cleanup old junk ===" >> logs/dl.log
rm -rf /tmp/wf_data/out_base /tmp/wf_data/out_sc /tmp/wf_data/probe /tmp/wf_data/tc100_train
df -BG /tmp | tail -1 >> logs/dl.log
cd /tmp/wf_data
for S in train-clean-360 train-other-500; do
  echo "=== download $S ===" >> /home/rintern18/PE-experiments/whisfusion/logs/dl.log
  N=$(echo $S | sed 's/train-clean-360/12/;s/train-other-500/12/')
  wget -q -O $S.tar.gz https://www.openslr.org/resources/12/$S.tar.gz 2>>/home/rintern18/PE-experiments/whisfusion/logs/dl.log
  echo "  downloaded $(du -sh $S.tar.gz 2>/dev/null | cut -f1)" >> /home/rintern18/PE-experiments/whisfusion/logs/dl.log
  tar xzf $S.tar.gz && rm -f $S.tar.gz
  echo "  extracted; flac now: $(find LibriSpeech/$S -name '*.flac' 2>/dev/null | wc -l)" >> /home/rintern18/PE-experiments/whisfusion/logs/dl.log
  df -BG /tmp | tail -1 >> /home/rintern18/PE-experiments/whisfusion/logs/dl.log
done
touch /home/rintern18/PE-experiments/whisfusion/logs/DL_DONE
