#!/usr/bin/env bash
# ray_bootstrap_follow.sh — v2 of ray_bootstrap.sh. Runs on EVERY pod of an sco acp job.
#
#
# ORIGIN COPY (2026-08-01): identical to k8s/ray_bootstrap_follow_v3.sh except that REPO
# defaults to VESPO_origin/origin_ops/tree (the unported VESPO @ aa1f3045). Nothing in this
# task writes to vespo_dev/k8s/, to VESPO/, or to VESPO_refract/, which other agents run.
# WHY v2 EXISTS (bug found 2026-07-29 on the first submission round):
#   VESPO's run scripts launch training with `ray job submit --no-wait`, which returns as
#   soon as the driver is accepted. v1 then reached the end of the script, the master pod's
#   COMMAND exited 0, and sco declared the whole job SUCCEEDED and tore the pods down —
#   killing the training ~30 s after it started. The job looked green while doing nothing.
#   (lichang-vespo-sync-n8-0729 / pt-hdwfc0uu hit exactly this.)
#
#   v2 blocks after submitting: it extracts the raysubmit_* id, streams the driver logs into
#   this pod's stdout (so the training log lands in the PFS log file, which v1 never captured),
#   waits for a terminal ray-job status, and exits with a code that reflects it.
#
#   v1 (ray_bootstrap.sh) is kept unmodified on purpose: editing a bash script while pods are
#   mid-execution can corrupt those running shells (bash re-reads from a byte offset).
#
# Master pod (hostname contains "-master-") starts the ray head, waits until all
# EXPECTED_NODES x 8 GPUs joined, runs the training script, then follows it to completion.
# Worker pods join the cluster and idle.
#
#   ray_bootstrap_follow.sh <run-script-relative-to-repo> [args...]
set -exo pipefail

RUN_SCRIPT="${1:?usage: ray_bootstrap_follow.sh <run-script-relative-to-repo> [args...]}"
shift || true

REPO="${VESPO_REPO:-/mnt/public_02/lichang93/jd_b200/vespo_dev/VESPO_origin/origin_ops/tree}"
EXPECTED_NODES="${EXPECTED_NODES:-8}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"

HEAD_IP=$(grep -F -- "-master-" /etc/hosts | awk '{print $1}' | head -n 1)
[ -n "$HEAD_IP" ] || { echo "ERROR: no -master- entry in /etc/hosts"; exit 1; }
echo "[bootstrap] head=$HEAD_IP host=$(hostname) repo=$REPO run=$RUN_SCRIPT"

ulimit -n 1048576 2>/dev/null || true

if [[ "$(hostname)" == *master* ]]; then
  echo "[bootstrap] role=master: ray head on $HEAD_IP"
  ray start --head --node-ip-address="$HEAD_IP" --port=6379 --dashboard-host=0.0.0.0

  EXPECTED_NODES="$EXPECTED_NODES" GPUS_PER_NODE="$GPUS_PER_NODE" python - <<'EOF'
import os, sys, time
import ray

expected = int(os.environ["EXPECTED_NODES"])
gpus_expected = expected * int(os.environ["GPUS_PER_NODE"])
ray.init(address="auto", ignore_reinit_error=True)
deadline = time.time() + 1800
while time.time() < deadline:
    alive = [n for n in ray.nodes() if n["Alive"]]
    gpus = sum(n["Resources"].get("GPU", 0) for n in alive)
    print(f"[bootstrap] alive_nodes={len(alive)}/{expected} gpus={gpus}/{gpus_expected}", flush=True)
    if len(alive) >= expected and gpus >= gpus_expected:
        sys.exit(0)
    time.sleep(5)
print("[bootstrap] ERROR: timed out waiting for ray workers", flush=True)
sys.exit(1)
EOF

  echo "[bootstrap] cluster ready; cd $REPO && bash $RUN_SCRIPT $*"
  cd "$REPO"

  SUBMIT_LOG=$(mktemp /tmp/vespo_submit_XXXXXX.log)
  set +e
  bash "$RUN_SCRIPT" "$@" 2>&1 | tee "$SUBMIT_LOG"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "[bootstrap] ERROR: run script exited rc=$rc before submitting"
    exit "$rc"
  fi

  JOB_ID=$(grep -oE "raysubmit_[A-Za-z0-9]+" "$SUBMIT_LOG" | head -n 1)
  if [ -z "$JOB_ID" ]; then
    echo "[bootstrap] ERROR: no raysubmit_* id in the run script output — cannot follow."
    echo "[bootstrap] Refusing to exit 0 (that would let sco tear down a live cluster)."
    exit 1
  fi
  echo "[bootstrap] submitted ray job $JOB_ID; following driver logs until terminal"

  # Stream the driver log into this pod's stdout (-> the PFS log file). `ray job logs
  # --follow` can drop on a transient dashboard hiccup, so re-attach until the job is
  # terminal rather than treating a dropped stream as the end of the run.
  # An UNPARSEABLE status is bounded: on the 2026-07-29 modelopt failure the status came
  # back empty and v2 looped forever holding 8 nodes on a dead driver. After
  # MAX_UNKNOWN consecutive unknowns we dump the raw output and exit non-zero.
  RAY_ADDR="http://127.0.0.1:8265"
  MAX_UNKNOWN=10
  unknown=0
  set +e
  while true; do
    ray job logs --address "$RAY_ADDR" --follow "$JOB_ID"
    RAW=$(ray job status --address "$RAY_ADDR" "$JOB_ID" 2>&1)
    # v3 FIX: `ray job status` prints lowercase ("Job 'raysubmit_x' succeeded"), but v2 grepped
    # case-sensitively for uppercase. Every SUCCESSFUL run therefore fell through to the
    # "unparseable" branch, burned 10 retries, and was force-reported FAILED -> exit 1 -> sco
    # tore the pods down. Observed 2026-07-31 on all four memprobe trials, which had in fact
    # completed their saves and validation. Match case-insensitively, then normalise.
    STATUS=$(printf '%s' "$RAW" | grep -oiE "SUCCEEDED|FAILED|STOPPED|RUNNING|PENDING" | tail -n 1 \
             | tr '[:lower:]' '[:upper:]')
    echo "[bootstrap] log stream ended; ray job status='${STATUS}'"
    case "$STATUS" in
      SUCCEEDED|FAILED|STOPPED) break ;;
      RUNNING|PENDING) unknown=0; echo "[bootstrap] still $STATUS — re-attaching in 30s"; sleep 30 ;;
      *)
        unknown=$((unknown + 1))
        echo "[bootstrap] WARNING: unparseable ray job status (attempt $unknown/$MAX_UNKNOWN). Raw:"
        printf '%s\n' "$RAW" | tail -20
        if [ "$unknown" -ge "$MAX_UNKNOWN" ]; then
          echo "[bootstrap] ERROR: giving up — cannot determine ray job state; treating as FAILED"
          STATUS="FAILED"; break
        fi
        sleep 30 ;;
    esac
  done
  set -e

  echo "[bootstrap] ray job $JOB_ID final status: $STATUS"
  [ "$STATUS" = "SUCCEEDED" ] && exit 0
  exit 1
else
  echo "[bootstrap] role=worker: join $HEAD_IP:6379"
  sleep 10
  ray start --address="${HEAD_IP}:6379"
  sleep inf
fi
