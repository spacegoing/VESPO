#!/usr/bin/env bash
# wd_status.sh — evidence bundle for the watchdog's periodic holistic check.
#
# This does NOT decide anything. It gathers; the model reads and judges. Deliberately broad:
# job state, log growth (freshness, not just existence), the raw tail, progress counters,
# validation points, known-failure greps, and disk. A tripwire-only monitor would miss the
# failures nobody anticipated, which is the whole reason this file dumps context instead of a
# verdict.
#
#   usage: wd_status.sh [JOB_ID] [LOG]
set -uo pipefail
export PATH=/root/.sco/bin:$PATH

JOB="${1:-pt-p0f9jamv}"
OPS=/mnt/public_02/lichang93/jd_b200/vespo_dev/VESPO_origin/origin_ops
LOG="${2:-$OPS/logs_sco/lichang-vespo-orig-n8-valn32-0801c.r0.log}"
CKPT="$OPS/checkpoints/vespo_experiments"

echo "=== [$(date -u +%H:%M:%SZ)] job $JOB"
sco acp jobs list --workspace-name ws-rl --aec2-name rldev 2>&1 | grep -F "$JOB" \
  | awk -F'|' '{gsub(/^ +| +$/,"",$8); gsub(/^ +| +$/,"",$9); print "  nodes="$8" state="$9}' \
  || echo "  (job not in list)"

# Absolute path + explicit existence test. A relative path here silently reports zeros --
# cwd drifts, and `|| echo 0` turns "file missing" into "nothing happening yet", which reads
# identically to a healthy-but-quiet job.
if [ ! -f "$LOG" ]; then
  echo "=== log NOT YET CREATED: $LOG"
  exit 0
fi
echo "=== log: $(stat -c '%s bytes, mtime %y' "$LOG")  (age $(( $(date +%s) - $(stat -c %Y "$LOG") ))s)"

echo "=== progress"
# tqdm elapsed is the honest wall-clock: timing_s/step excludes save and validation, so any
# throughput read off it is 13-27% optimistic.
strings "$LOG" 2>/dev/null | grep -aoE "[0-9]+/[0-9]+ \[[0-9]+:[0-9]{2}:[0-9]{2}<[^]]*\]" | tail -2
_n=$(grep -ac 'step:' "$LOG" 2>/dev/null); echo "  step lines: ${_n:-0}   (ray repeats lines; treat as a floor, not a count)"
echo "  scratch/resume: $(grep -aoE 'Training from scratch|Load from checkpoint folder[^ ]*' "$LOG" 2>/dev/null | tail -1)"

echo "=== validation points (mean@k = the paper's avg@k; NOT best@k)"
grep -aoE "val-core/[^ ]*/(aime25|aime_2024|amc23|MATH-500|math500)/acc/mean@[0-9]+:[0-9.]+" "$LOG" 2>/dev/null \
  | tail -8 || echo "  (none yet)"

echo "=== known-failure tripwires (a quiet grep here is NOT health)"
for pat in "OutOfMemoryError" "Traceback (most recent call last)" "ModuleNotFoundError" "EADDRINUSE" \
           "Engine core initialization failed" "RayTaskError" "CUDA error" "ncclInternalError|ncclUnhandledCudaError|NCCL error" \
           "manifest invalid" "ERROR: giving up" "HarmonyError|failed to download or load vocab" "ActorDiedError" "raysubmit"; do
  # NOT `$(grep -c ... || echo 0)`: grep exits 1 on no-match, so that idiom yields the
  # two-line string "0\n0", which is != "0" and reports every clean tripwire as a hit.
  n=$(grep -aciE "$pat" "$LOG" 2>/dev/null); n=${n:-0}
  [ "$n" -gt 0 ] 2>/dev/null && echo "  $pat: $n"
done

echo "=== last 30 meaningful lines"
# The raw log carries binary blobs (a PFS host->volume map the mount tool dumps into stdout),
# so `tail` alone renders as garbage and hides the real trailing lines. Pull printable runs
# only, drop that host map, and clip each line -- one megatron TransformerConfig repr is ~6 kB
# and would otherwise BE the whole tail.
strings -n 8 "$LOG" 2>/dev/null | grep -avE "^HOST-|quarkfs|^\[0m *\"" | cut -c1-240 | tail -30

echo "=== checkpoints / disk"
[ -d "$CKPT" ] && du -sh "$CKPT"/* 2>/dev/null | tail -5 || echo "  (no checkpoint dir yet)"
df -h /mnt/public_02 2>/dev/null | tail -1
