#!/usr/bin/env bash
# ============================================================================
# vespo_memprobe_N_2.sh -- MEMORY-BUDGET TRIAL, not a training run.
#
# PURPOSE: measure, rather than infer, the two quantities in the checkpoint-save
# OOM budget (see reports/vespo_oom_forensics.html):
#   (a) the Megatron restore cost -- computed as 1.423+1.423+6.750+6.750 = 16.35 GiB
#   (b) the vLLM footprint vs gpu_memory_utilization -- computed as
#       requested = util x 139.80 GiB, but OBSERVED ~18.65 GiB higher, unexplained.
#
# Per-GPU memory depends on TP=2 and EP=8 (16 GPUs), NOT on node count, so 2 nodes
# reproduce the exact per-GPU budget of the 8-node runs at a quarter of the cost.
#
# The run is deliberately tiny (small batch, short responses, one benchmark) because
# the budget is independent of both -- pt-jbexb1fc OOM'd at resp_len 1030 while a
# healthy 0.60 run sits at 5159. If 0.75 OOMs here too, that independence is proven.
#
# Sequence: load -> 1 generation batch -> 1 validation -> 1 checkpoint save.
# The save is the measurement point (validation leaves the engine holding memory).
#
# Instrumentation:
#   VESPO_MEM_PROBE=1     per-buffer sizes + free/total GPU memory at every resize
#                         (verl/utils/megatron_utils.py, opt-in, no-op when unset)
#   VLLM_LOGGING_LEVEL    DEBUG -> vLLM prints "Initial free memory", "Requested
#                         memory", "Available KV cache memory", "GPU KV cache size"
#   nvidia-smi sampler    per-process used_memory every 5s -> $PROBE_DIR
# ============================================================================
set -x
ENGINE=${1:-vllm}

#export WANDB_RUN_ID=""
#export WANDB_RESUME="must"  # or "must" or "never"

export NCCL_TIMEOUT=3600
export NCCL_ASYNC_ERROR_HANDLING=1

# ============================================================================
# VESPO with Gamma-IS Loss for Qwen3-30B-A3B (Megatron Backend)
#
# This script runs VESPO training with Megatron for MoE models like
# Qwen3-30B-A3B that require expert parallelism.
#
# Key differences from FSDP:
# - Uses Megatron for training (actor.strategy=megatron)
# - Supports expert parallelism (EP=8 for Qwen3-30B-A3B)
# - Uses mbridge for HF->Megatron config conversion
# - Uses ISReshapeMegatronActorRolloutRefWorker for per-update metrics
#
# Experiment Configuration: Gamma-IS with k_pos, lambda_pos, k_neg, lambda_neg
# ============================================================================
#
# ============================================================================
# PAPER-ALIGNED VARIANT of vespo_N_8.sh   (VESPO, arXiv 2602.10693)
#
#   diff recipe/vespo/run/sync/vespo_N_8.sh recipe/vespo/run/sync/vespo_paper_N_8.sh
#
# Everything is inherited from vespo_N_8.sh unchanged except the items below. Each change is
# quoted against the paper source (vespo_dev/vespo_tex/main.tex, arXiv e-print 2602.10693).
#
# 1. val_kwargs.n   4 -> 32
#    main.tex:1366  "Math evaluation reports avg@$k$ with $k{=}32$ for AIME, $k{=}16$ for AMC,
#    and $k{=}4$ for MATH-500."  verl exposes one val_kwargs.n, so 32 covers all three: avg@k
#    is an UNBIASED estimator of the single-sample pass rate for ANY k, so a larger k only
#    shrinks the error bar, it never biases the comparison against avg@16 / avg@4.
#    The earlier runs used n=4 and were read off best@4 / maj@4, which are NOT the paper's
#    metric -- best-of-4 is systematically optimistic and inflated every benchmark.
#
# 2. MATH-500 added to the validation set
#    main.tex:411 evaluates "AIME 2024/2025, AMC 2023, and MATH-500". VESPO's own run script
#    omits MATH-500, so the paper's headline "Avg" column could not be computed at all.
#    Preprocessed with VESPO's own tool (recipe/vespo/tools/preprocess_datasets.py
#    --datasets math500), then filtered identically to the rest: 500 -> 500 rows, none dropped.
#
# 3. trainer.total_training_steps = 188   (NEW -- previously unbounded)
#    main.tex:1363  "Each run executes $1{,}500$ gradient steps".
#    main.tex:1378  "Each rollout batch is split into $N$ mini-batches for sequential gradient
#    updates" -- so a gradient step is ONE mini-batch optimizer step, and there are N=8 per
#    rollout batch. total_training_steps is in ROLLOUT-BATCH units in this trainer, so
#    1500/8 = 187.5 -> 188 batches = 1504 gradient steps.
#    Without it the run follows total_epochs=1 over the 100x-repeated dapo_math = 874 batches
#    = 6992 gradient steps, i.e. 4.7x the paper's schedule.
#
# 4. test_freq  4 -> ${TEST_FREQ:-11}     <-- NOT a paper setting. Read this one.
#    The paper gives no inline eval cadence; "Best checkpoint per method is selected by average
#    accuracy" (main.tex:411) implies periodic evaluation, and the density of its AIME panels
#    (~15-20 points over 1500 gradient steps) implies roughly every 10 rollout batches.
#    11 gives 17 validation points over the 188-batch run.
#
#    COST, computed properly (an earlier revision of this file used 100 on a WRONG estimate that
#    validation would "dominate wall-clock several times over" -- do not repeat that reasoning):
#      one validation     = n_val_prompts x val_kwargs.n  = 600 x 32 = 19,200 generations
#      one training batch = train_batch_size x rollout.n  = 2048 x 8 = 16,384 generations
#      => one validation ~ 1.17 batches of GENERATION ~ 0.6 batches of wall-clock (gen ~52% of step)
#    So 17 validations ~ 10 batch-equivalents ~ +5% wall-clock. The bad earlier estimate came from
#    scaling the previous 400-generation validation by 48x; 400 requests over 32 vLLM replicas is
#    ~12 per replica, i.e. LATENCY-bound, so its per-request cost is not representative -- 19,200
#    requests saturate the replicas and are THROUGHPUT-bound.
#
# 5. save_freq  100 -> ${TEST_FREQ}  (ALIGNED WITH test_freq),  max_ckpt_to_keep = 3
#    save_freq now defaults to test_freq so every validation has a co-located checkpoint and the
#    best-scoring step is recoverable. This makes EVERY save follow a validation, which is only
#    safe because recipe/vespo/code/trainer.py now sleeps/wakes vLLM around _save_checkpoint().
#    Saving alongside every validation so a resume never loses more than 11 batches (this run has
#    been restarted several times) and so the accuracy-selected step has a nearby checkpoint.
#    17 saves x ~170 s ~ +2.5% wall-clock. Disk stays bounded at 3 x 398 GiB ~ 1.2 TiB by
#    max_ckpt_to_keep -- the original save_freq=1 with unlimited retention wrote 34 TiB in 3.5 h
#    on a shared PFS already 88% full.
#    NOTE: retention 3 keeps only the last three checkpoints. Reporting the paper's
#    best-checkpoint number needs only the validation METRICS (all 17 land in wandb), so this is
#    sufficient for reproduction; raise max_ckpt_to_keep only if you need the best checkpoint's
#    actual weights (17 x 398 GiB ~ 6.6 TiB).
#
# DELIBERATELY NOT CHANGED
#   * NNODES stays 8 (64 GPUs). The paper used "32 H20 GPUs" (main.tex:411), but that is
#     infrastructure, not algorithm: our own 8-vs-16-node experiment measured grad_norm agreeing
#     to 0.04 sd and phi_mean to 0.02 sd, so node count is provably algorithm-neutral here.
#     H200 != H20 in any case, so "32 GPUs" cannot be reproduced literally. NNODES=4 for a
#     literal 32-GPU match.
#   * gbs 2048 / mbs 256 (N=8), (c1,c2)=(2.0,3.0) for A>0 and (3.0,2.0) for A<0, 16384 max
#     sequence length, rollout.n=8, lr, entropy_coeff, KL settings, TP/PP/EP: all of these
#     ALREADY match the paper (main.tex:411, 1363, 1375) and are untouched.
# ============================================================================

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)

ALGO="vespo"
OBJECT="math"
DATASET="dapo_math"


MODEL_FULL="/mnt/public_02/lichang93/jd_b200/models/Qwen3-30B-A3B-Base"
MODEL="qwen3-30b-a3b"

# Data Configuration
DATA_ROOT="/mnt/public_02/lichang93/jd_b200/datasets/vespo_filtered"  # pre-filtered: see prefilter_vespo_datasets.py + FILTER_MANIFEST.json
TRAIN_DATA_PATH="${DATA_ROOT}/${DATASET}/train.parquet"
# paper (main.tex:411) evaluates AIME24/25, AMC23 AND MATH-500
# Validation burst size. aime25 alone (30 prompts x 32 = 960 gens) is enough to leave the
# engine awake, but production validates 4 benchmarks (~600 prompts x 32 = 19,200 gens) --
# a far longer burst, which is what keeps the cuMem spike up THROUGH the checkpoint save.
# Set VAL_FULL=1 to reproduce production's burst.
if [ "${VAL_FULL:-0}" = "1" ]; then
  TEST_DATA_PATH="[${DATA_ROOT}/amc23/test.parquet,${DATA_ROOT}/aime25/test.parquet,${DATA_ROOT}/aime_2024/test.parquet,${DATA_ROOT}/math500/test.parquet]"
else
  TEST_DATA_PATH="[${DATA_ROOT}/aime25/test.parquet]"
fi

# Parallelism Configuration
PP=1
VPP=None
TP=2
EP=8
ETP=1
VLLM_INFER_TP=2

# Memory Configuration
offload=True
# 0.75 -> 0.60. This is the ONLY thing that actually prevents the save-after-validation OOM.
#
# _save_checkpoint() -> megatron_utils.py:641 load_megatron_model_to_gpu() needs ~6.75 GiB to pull
# the param_offload'ed weights back. vLLM reserves gpu_memory_utilization x 139.8 GiB up front and
# holds it for the life of the engine, so at 0.75 only ~35 GiB is left for the trainer -- and once
# responses lengthen, that ran out (jobs pt-wx1ewnu9, pt-jbexb1fc: 1.57-2.29 GiB free, then a
# livelock retrying the reload).
#
# Do NOT try to free it around the save instead. Both engine-side routes are dead ends:
#   * release_kv_cache_replicas() is a NO-OP -- verl/workers/rollout/vllm_rollout/
#     vllm_async_server.py:835-845 has an empty body and a "TODO: support true release of kv_cache".
#     It reports "kv released in 0.0s" and frees nothing, which is why step 66 survived (headroom by
#     luck at short response lengths) and step 98 did not.
#   * sleep_replicas() does free memory, but nothing in the fit loop can wake it: wake_up_replicas()
#     has zero callers and wedged all three runs on 2026-07-30 16:14 (save completed, iteration never
#     finished). update_weights() restores the engine on the normal path, but its release/resume
#     kv_cache steps are the same no-op stubs.
#
# Cost of 0.60, from the KV arithmetic in reports/vllm_kv_cache_math.html (96 KiB/token/engine):
#   util 0.75 -> KV ~70.4 GiB -> 1.54M tok/engine -> ~93 concurrent seqs @16k ctx, ~295 @5k
#   util 0.60 -> KV ~49.4 GiB -> 1.08M tok/engine -> ~65 concurrent seqs @16k ctx, ~207 @5k
# and trainer headroom 35 GiB -> 56 GiB, i.e. ~8x the 6.75 GiB the save needs. Validation stays
# throughput-bound (600 seqs/engine queued vs ~207 resident), so expect it modestly slower, not 1.5x.
gpu_memory_utilization=${GPU_MEM_UTIL:-0.60}   # swept by the trial

# Batch Size Configuration
BATCH_SIZE=${BATCH_SIZE:-64}
MINI_BATCH=${MINI_BATCH:-64}
use_dynamic_bsz=True
micro_bs=2

N=$((BATCH_SIZE / MINI_BATCH))

# Sequence Length Configuration
max_prompt_length=1024
max_response_length=${MAX_RESP_LEN:-2048}      # tiny: budget is length-independent
actor_ppo_max_token_len=16384
infer_ppo_max_token_len=16384

# R2: enable routing replay
# R3: enable rollout routing replay
# If enabling R3, please set actor_rollout_ref.rollout.enable_rollout_routing_replay=True
# R3 example is based on vllm related pr https://github.com/vllm-project/vllm/pull/5322
ROUTING_REPLAY_MODE="disabled"

# Validation sample count. Also embedded in EXP_NAME below: two runs that differ only in
# val_kwargs.n MUST get different experiment names, or they share trainer.default_local_dir and
# resume_mode=auto makes the second resume from the first's checkpoint.
VAL_N=${VAL_N:-32}

# VESPO parameters
K_POS=${K_POS:-2.0}
LAMBDA_POS=${LAMBDA_POS:-3.0}
K_NEG=${K_NEG:-3.0}
LAMBDA_NEG=${LAMBDA_NEG:-2.0}

PROJECT_NAME="vespo_experiments"
# EXP_SUFFIX: appended to EXP_NAME (empty by default => byte-identical to before).
# Its ONLY purpose is to give a run its own trainer.default_local_dir. Use it when you want a
# run that must NOT resume from an existing checkpoint tree -- e.g. the from-scratch twin of a
# resumed run, where the whole point is that the two trajectories are independent.
EXP_SUFFIX=${EXP_SUFFIX:-_memprobe_u${GPU_MEM_UTIL:-0.60}}
EXP_NAME="${ALGO}_${ROUTING_REPLAY_MODE}_${OBJECT}_${DATASET}_${MODEL}_${K_POS}_${LAMBDA_POS}_${K_NEG}_${LAMBDA_NEG}_N_${N}_paper_valn${VAL_N}${EXP_SUFFIX}"


# ============ Ray Configuration ============
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/recipe/vespo/run/runtime_env.yaml"}
NNODES=${NNODES:-2}  # 4 nodes (32 GPUs total)
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

# ============ Megatron Parallelism Configuration ============
# For Qwen3-30B-A3B MoE model:
# - Expert Parallelism (EP) = 8 (matches the number of experts)
# - Tensor Parallelism for training = 1 (can increase for larger batch)
# - Tensor Parallelism for inference = 4 (vLLM rollout)

# ============ Dynamic Runtime Env for WANDB Resume ============
# Create a temporary runtime_env file to dynamically set WANDB_RUN_ID
TEMP_RUNTIME_ENV=$(mktemp /tmp/runtime_env_XXXXXX.yaml)
cp "${RUNTIME_ENV}" "${TEMP_RUNTIME_ENV}"

# Define a helper function to set or update key-value pairs under env_vars
set_env_var() {
    local file=$1
    local key=$2
    local value=$3

    # Check if the key exists (with two-space indentation)
    if grep -q "^  ${key}:" "${file}"; then
        # If it exists, replace the value
        sed -i "s/^  ${key}:.*/  ${key}: \"${value}\"/" "${file}"
    else
        # If it does not exist, append after env_vars:
        # First check if env_vars: exists in the file
        if grep -q "^env_vars:" "${file}"; then
            # Insert the new key-value pair after the env_vars: line
            sed -i "/^env_vars:/a\  ${key}: \"${value}\"" "${file}"
        else
            # If env_vars: does not exist either, add it first then the key-value pair
            echo "env_vars:" >> "${file}"
            echo "  ${key}: \"${value}\"" >> "${file}"
        fi
    fi
}

if [ -n "${WANDB_RUN_ID}" ]; then
    echo "[INFO] Resuming WANDB run: ${WANDB_RUN_ID} (resume=${WANDB_RESUME})"
    set_env_var "${TEMP_RUNTIME_ENV}" "WANDB_RUN_ID" "${WANDB_RUN_ID}"
    set_env_var "${TEMP_RUNTIME_ENV}" "WANDB_RESUME" "${WANDB_RESUME}"
else
    echo "[INFO] Starting new WANDB run"
    # Do nothing, or explicitly remove these keys
fi

# ---- probe env vars MUST travel in runtime_env: they are read inside ray workers,
# ---- not in this shell (megatron_utils runs in the WorkerDict process).
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_MEM_PROBE" "1"
set_env_var "${TEMP_RUNTIME_ENV}" "VLLM_LOGGING_LEVEL" "DEBUG"
# vLLM-side probe: reports what the vLLM PROCESS holds, incl. memory outside torch's
# allocator (the cuMem KV pool under enable_sleep_mode). Opt-in, defaults off.
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_VLLM_MEM_PROBE" "${VESPO_VLLM_MEM_PROBE:-0}"
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_VLLM_MEM_PROBE_SEC" "${VESPO_VLLM_MEM_PROBE_SEC:-15}"
# verl's OWN GPU-memory logging around the weight sync ("Before/After resume weights",
# "After update_weights", "After resume kv_cache") is gated behind VERL_LOGGING_LEVEL,
# which defaults to WARN (engine_workers.py:58). DEBUG turns on a free phase-by-phase
# breakdown of exactly the sequence that precedes the checkpoint save.
set_env_var "${TEMP_RUNTIME_ENV}" "VERL_LOGGING_LEVEL" "${VERL_LOGGING_LEVEL:-INFO}"
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_MEM_SNAPSHOT" "${VESPO_MEM_SNAPSHOT:-0}"
# PROBE_DIR must be defined BEFORE this line: it was previously first assigned in the
# sampler block further down, so VESPO_SNAPSHOT_DIR expanded to "" and torch snapshots
# landed at container-root /oom_driver_*.pickle (ephemeral, lost with the pod).
PROBE_DIR="${PROBE_DIR:-/mnt/public_02/lichang93/jd_b200/vespo_dev/oom_forensics/probe_${TRIAL_ID:-local}}"
mkdir -p "$PROBE_DIR"
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_SNAPSHOT_DIR" "${PROBE_DIR}"
set_env_var "${TEMP_RUNTIME_ENV}" "VESPO_SAVE_BEFORE_WEIGHT_SYNC" "${VESPO_SAVE_BEFORE_WEIGHT_SYNC:-0}"

# Use the modified temporary file
RUNTIME_ENV="${TEMP_RUNTIME_ENV}"


# Launch Training
# Using recipe.vespo.code.main_ppo with Megatron strategy

# ---- per-process GPU memory sampler ---------------------------------------------
# nvidia-smi DOES work inside these pods (verified manually: it lists
# actor_rollout_* and VLLM::Worker_TP* per GPU). An earlier version of this sampler
# died a few minutes in and wrote only zeros, which I wrongly read as "containers
# hide GPU processes". Hardened here: setsid so it survives job-control changes,
# no EXIT trap that could kill it, explicit flush, and it records the PROCESS NAME
# so trainer vs vLLM is unambiguous.
#
# NOTE ON ATTRIBUTION: a TP=2 vLLM engine spans 2 GPUs with 2 worker processes, and
# BOTH appear on BOTH GPUs (e.g. Worker_TP0 4104MiB on GPU0 + Worker_TP1 538MiB on
# GPU0). PyTorch's OOM text names only one "Process N", so it under/over-attributes.
# Sum by process-name prefix, never trust a single PID.
PROBE_DIR="${PROBE_DIR:-/mnt/public_02/lichang93/jd_b200/vespo_dev/oom_forensics/probe_${TRIAL_ID:-local}}"
mkdir -p "$PROBE_DIR"
PROBE_INT="${PROBE_INT:-5}"
setsid bash -c '
  d="$1"; iv="$2"; h=$(hostname)
  echo "ts,host,gpu,pid,proc_name,used_mib" > "$d/procmem.$h.csv"
  echo "ts,host,gpu,used_mib,total_mib"     > "$d/gpumem.$h.csv"
  while true; do
    ts=$(date +%s)
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory                --format=csv,noheader,nounits 2>/dev/null       | awk -v t="$ts" -v h="$h" -F", *" "{print t\",\"h\",\"\$1\",\"\$2\",\"\$3\",\"\$4}" >> "$d/procmem.$h.csv"
    nvidia-smi --query-gpu=index,memory.used,memory.total                --format=csv,noheader,nounits 2>/dev/null       | awk -v t="$ts" -v h="$h" -F", *" "{print t\",\"h\",\"\$1\",\"\$2\",\"\$3}" >> "$d/gpumem.$h.csv"
    sleep "$iv"
  done
' _ "$PROBE_DIR" "$PROBE_INT" >/dev/null 2>&1 &
echo "[memprobe] nvidia-smi sampler started (interval ${PROBE_INT}s) -> $PROBE_DIR"

ray job submit --no-wait \
    --runtime-env="${RUNTIME_ENV}" \
    --address "${RAY_ADDRESS}" \
    --working-dir "${WORKING_DIR}" \
    -- python3 -m recipe.vespo.code.main_ppo --config-path=../../../verl/trainer/config \
    --config-name=ppo_megatron_trainer \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA_PATH \
    data.val_files=$TEST_DATA_PATH \
    data.train_batch_size=$BATCH_SIZE \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    +data.stale_iteration=0 \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    +data.seed=42 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.path=$MODEL_FULL \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.router_replay.mode=${ROUTING_REPLAY_MODE} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_enable_deepep=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=flex \
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True \
    actor_rollout_ref.actor.megatron.param_offload=${offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    actor_rollout_ref.actor.megatron.grad_offload=${offload} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$micro_bs \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$PP \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TP \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=$EP \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=$ETP \
    +actor_rollout_ref.actor.global_batch_info.dp_size=1 \
    actor_rollout_ref.actor.policy_loss.loss_mode=vespo \
    +actor_rollout_ref.actor.policy_loss.vespo.k_pos=$K_POS \
    +actor_rollout_ref.actor.policy_loss.vespo.lambda_pos=$LAMBDA_POS \
    +actor_rollout_ref.actor.policy_loss.vespo.k_neg=$K_NEG \
    +actor_rollout_ref.actor.policy_loss.vespo.lambda_neg=$LAMBDA_NEG \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.calculate_entropy=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$micro_bs \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$VLLM_INFER_TP \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$micro_bs \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=$PP \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=$TP \
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=$EP \
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=$ETP \
    actor_rollout_ref.ref.megatron.param_offload=${offload} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=recipe/vespo/code/reward_function.py \
    custom_reward_function.name=$OBJECT \
    reward_model.reward_manager=prime_loop \
    reward_model.num_workers=16 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name="$EXP_NAME" \
    trainer.nnodes=$NNODES \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=False \
    trainer.default_local_dir=/mnt/public_02/lichang93/jd_b200/vespo_dev/checkpoints/$PROJECT_NAME/$EXP_NAME \
    trainer.save_freq=${SAVE_FREQ:-1} \
    +trainer.max_ckpt_to_keep=3 \
    trainer.test_freq=${TEST_FREQ:-1} \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-16} \
    trainer.total_epochs=1 \
    trainer.balance_batch=False 2>&1