#!/usr/bin/env bash
# sco_submit_pi.sh — self-contained submitter for the parallel_infer/ veFaaS flood.
# Frozen adaptation of tengshiyuan's sco_submit.sh, with three differences:
#   * cluster (AEC2) is chosen by the conf (default: rldev) instead of being
#     hard-locked to rltest.
#   * WORKER_SPEC is DISCOVERED DYNAMICALLY from the target cluster (see below)
#     instead of being hardcoded — so new/renamed GPU instance families are picked
#     up automatically and we never hand sco a spec that doesn't exist there.
#   * no --wait (job is created and runs async; monitor via the PFS heartbeats).
# Their file is untouched.
#
# WHY dynamic: sco enforces TWO rules on --worker-spec, and both bit us:
#   1. every listed spec must EXIST on the target cluster, else the whole submit is
#      rejected with the misleading `INVALID_PARAMETER, invalid TrainingJob.Name`
#      (e.g. n11ls.ru.i10l.8 exists on rltest but NOT on rldev);
#   2. all listed specs must have the SAME chip count, else `tjInvalidDeviceNum`.
#   A single hardcoded "unified" list therefore fails on some cluster. Instead we
#   query the cluster and take EVERY family with exactly GPU_PER_NODE chips —
#   satisfying both rules while giving maximum placement redundancy.
#
#   ./sco_submit_pi.sh <conf>            # DRY-RUN
#   ./sco_submit_pi.sh <conf> --submit   # launch
set -euo pipefail
export PATH="$HOME/.sco/bin:$PATH"

CONF="${1:-}"; ACTION="${2:-}"
[ -n "$CONF" ] && [ -f "$CONF" ] || { echo "usage: $0 <job.conf> [--submit]"; exit 1; }

# ---- org defaults ----
WORKSPACE="ws-rl"
CLUSTER="rldev"                                        # conf may override (rldev is idle, 48 nodes)
# WORKER_SPEC intentionally EMPTY: if the conf doesn't pin one, it is discovered
# from the target cluster (every family with GPU_PER_NODE chips). A conf that wants
# a specific/CPU-only spec (e.g. the 1-node API helpers) just sets WORKER_SPEC itself.
WORKER_SPEC=""
GPU_PER_NODE="${GPU_PER_NODE:-8}"                      # conf may override (4, 2, 1 ...)
STORAGE_MOUNT="01975ea3-59a4-700c-a532-8ac0191397c4:/mnt/public,019808a4-7f4f-7362-b4c7-0edbc6fd849d:/mnt/public_02"
PUBLIC02_ONLY_MOUNT="019808a4-7f4f-7362-b4c7-0edbc6fd849d:/mnt/public_02"
ENV_VARS=""
FRAMEWORK="pytorch"; PRIORITY="NORMAL"; QUOTA="reserved"; WORKER_NODES=1; COMMAND="sleep inf"; EXTRA_FLAGS=""
FAULT_TOLERANCE="false"; RETRY_TIMES="100"
WAIT="${WAIT:-false}"                                  # default async; set WAIT=true to block

# ---- load conf (may override CLUSTER / WORKER_SPEC / everything) ----
# shellcheck disable=SC1090
source "$CONF"
AEC2="${CLUSTER}"

: "${JOB_NAME:?JOB_NAME required in $CONF}"
: "${IMAGE:?IMAGE required in $CONF}"

# ---- guards ----
[ "$QUOTA" = "spot" ] && [ "$PRIORITY" = "HIGHEST" ] && { echo "ERROR: spot cannot be HIGHEST priority"; exit 2; }
[[ "$WORKER_NODES" =~ ^[0-9]+$ ]] && [ "$WORKER_NODES" -ge 1 ] && [ "$WORKER_NODES" -le 64 ] || { echo "ERROR: WORKER_NODES must be 1..64"; exit 2; }
case "$JOB_NAME" in
  *vllm*|*sglang*|*ray*|*raylet*|*gcs_server*|*plasma_store*|*EngineCore*|*VllmWorker*)
    echo "ERROR: JOB_NAME '$JOB_NAME' contains a forbidden token"; exit 2 ;;
esac

# ---- resolve WORKER_SPEC: query the cluster, take EVERY ${GPU_PER_NODE}-GPU family ----
# Conf-pinned WORKER_SPEC always wins (CPU-only helper jobs rely on this).
if [ -z "${WORKER_SPEC:-}" ]; then
  echo "[spec] discovering ${GPU_PER_NODE}-GPU worker specs on cluster '$AEC2' ..."
  _specs_raw="$(sco aec2 clusters list-workerspec --aec2-name "$AEC2" --workspace-name "$WORKSPACE" 2>/dev/null || true)"
  # Table cols: | WORKER SPEC | CHIP MODEL | CHIP COUNT | CPU | VCPU COUNT | MEMORY | ZONE |
  # Keep rows whose CHIP COUNT == GPU_PER_NODE; order by vCPU desc (beefiest first),
  # dedupe, join with commas. Wrapped continuation rows have an empty spec -> skipped.
  WORKER_SPEC="$(printf '%s\n' "$_specs_raw" | awk -F'|' -v want="$GPU_PER_NODE" '
      NF >= 8 {
        spec=$2; chips=$4; vcpu=$6;
        gsub(/^[ \t]+|[ \t]+$/, "", spec);
        gsub(/^[ \t]+|[ \t]+$/, "", chips);
        gsub(/^[ \t]+|[ \t]+$/, "", vcpu);
        if (spec ~ /^[A-Za-z0-9]/ && chips ~ /^[0-9]+$/ && chips+0 == want+0 && vcpu ~ /^[0-9]+$/)
          printf "%s\t%s\n", vcpu, spec;
      }' | sort -k1,1 -rn | awk -F'\t' '!seen[$2]++ {print $2}' | paste -sd, -)"

  if [ -n "$WORKER_SPEC" ]; then
    echo "[spec] discovered on $AEC2: $WORKER_SPEC"
  else
    # Fallback (query failed: no sco, proxy, or API hiccup). Last-known-good per cluster.
    case "$AEC2" in
      rldev)  WORKER_SPEC="n11ls.ru.i30.8,n11ls.ru.i10.8" ;;
      rltest) WORKER_SPEC="n11ls.ru.i10l.8,n11ls.ru.i10.8" ;;
      *)      echo "ERROR: could not discover worker specs on '$AEC2' and no fallback known."
              echo "       Set WORKER_SPEC explicitly in $CONF."; exit 2 ;;
    esac
    echo "[spec] WARNING: discovery failed — using last-known-good fallback: $WORKER_SPEC" >&2
  fi
fi

# ---- build command ----
CMD=( sco acp jobs create
  --workspace-name "$WORKSPACE"
  --aec2-name "$AEC2"
  --job-name "$JOB_NAME"
  --container-image-url "$IMAGE"
  --training-framework "$FRAMEWORK"
  --worker-spec "$WORKER_SPEC"
  --worker-nodes "$WORKER_NODES"
  --priority "$PRIORITY"
  --quota-type "$QUOTA"
  --storage-mount "$STORAGE_MOUNT"
  --env "$ENV_VARS"
  --command "$COMMAND" )
if [ "$FAULT_TOLERANCE" = "true" ]; then
  CMD+=( --enable-fault-tolerance=true --retry-times="$RETRY_TIMES" )
fi
[ "$WAIT" = "true" ] && CMD+=( --wait )
[ -n "$EXTRA_FLAGS" ] && CMD+=( $EXTRA_FLAGS )

echo "=================================================================="
echo " workspace   : $WORKSPACE"
echo " cluster     : $AEC2"
echo " job-name    : $JOB_NAME"
echo " image       : $IMAGE"
echo " spec/nodes  : $WORKER_SPEC  x $WORKER_NODES"
echo " priority    : $PRIORITY / $QUOTA   wait=$WAIT"
echo " command     : $COMMAND"
echo "------------------------------------------------------------------"
echo "resolved command:"; printf '  %q ' "${CMD[@]}"; echo
echo "=================================================================="
if [ "$ACTION" = "--submit" ]; then
  echo ">>> submitting..."; "${CMD[@]}"
else
  echo ">>> DRY-RUN. Re-run with --submit to actually launch."
fi
