cd /home/rintern18/PE-experiments/whisfusion
{ echo "=== /tmp/wf_data top ==="; ls -la /tmp/wf_data/ 2>&1
echo "=== tc100_train listing ==="; ls -la /tmp/wf_data/tc100_train/ 2>&1 | head
echo "=== .pt count (top) ==="; ls /tmp/wf_data/tc100_train/*.pt 2>/dev/null | wc -l
echo "=== .pt count (recursive) ==="; find /tmp/wf_data/tc100_train -name '*.pt' 2>/dev/null | wc -l
echo "=== sample recursive paths ==="; find /tmp/wf_data/tc100_train -name '*.pt' 2>/dev/null | head -3
echo "=== val ==="; find /tmp/wf_data/tc100_val -name '*.pt' 2>/dev/null | wc -l ; } > logs/lsdata.log 2>&1
touch logs/LS_DONE
