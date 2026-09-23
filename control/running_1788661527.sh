cd /home/rintern18/PE-experiments/whisfusion
cp -n /tmp/wf_data/lora_heads.pt models_stage11/lora_heads.pt 2>/dev/null
cp -n /tmp/wf_data/base.safetensors models_stage11/base.safetensors 2>/dev/null
cp -n /tmp/wf_data/ckpt.pt models_stage11/whisfusion_stage2_decoder.pt 2>/dev/null
echo "preserved to /home:" > logs/preserve.log
ls -la models_stage11/ | awk '{print $5, $9}' >> logs/preserve.log
touch logs/PRESERVE_DONE
