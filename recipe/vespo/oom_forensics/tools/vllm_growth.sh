#!/usr/bin/env bash
# vLLM's OWN footprint = torch_alloc + outside_torch  (device_used also counts the trainer)
L=/mnt/public_02/lichang93/jd_b200/vespo_dev/logs_sco
f="$L/$1.r0.log"; [ -e "$f" ] || { echo "FATAL missing $f"; exit 1; }
strings "$f" | grep -ao "\[VLLMMEM\] dev=0 n=[0-9]* device_used=[0-9.]*GiB.*outside_torch=[0-9.]*GiB" \
 | sed -E 's/.*n=([0-9]+) device_used=([0-9.]+)GiB.*torch_alloc=([0-9.]+)GiB.*outside_torch=([0-9.]+)GiB/\1 \2 \3 \4/' \
 | sort -un -k1,1 \
 | awk '$3>1{own=$3+$4; if(first==0){first=own} printf "n=%-4s vllm_own=%8.3f  torch=%8.3f  cuMem=%7.3f  growth=%+6.3f\n",$1,own,$3,$4,own-first}'
