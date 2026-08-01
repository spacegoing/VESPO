#!/bin/bash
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
# ORIGINAL-STACK PAPER-PROTOCOL VARIANT of vespo_N_8.sh
#   VESPO origin/main @ aa1f3045 (2026-02-12), run on the fork-point-era verl base image.
#
#   diff recipe/vespo/run/sync/vespo_N_8.sh recipe/vespo/run/sync/vespo_orig_paper_N_8.sh
#
# PURPOSE. Everything else in this project reproduces VESPO by PORTING it onto modern verl.
# This script runs the ORIGINAL, unported code so we learn whether the paper numbers are
# reachable on the original stack at all, independently of the migration. The comparison
# target is the stitched `_scratch` reference curve (27 points, batch 33 -> 836, avg 61.13,
# MATH-500 73.66), produced by the MIGRATED tree under the protocol below.
#
# INVARIANT. NOT ONE LINE OF ALGORITHM CODE IS TOUCHED. `git diff aa1f3045 -- .` on this
# worktree returns this file and nothing else. Every delta below is a LAUNCHER argument
# (paths, protocol, memory), never a code change.
#
# The deltas are EXACTLY those of the migrated tree's vespo_paper_N_8.sh, so that the only
# difference between this run and the reference curve is the code + the image. Each is
# reproduced here with the same justification; see that file for the long form.
#
# 1. Real paths for MODEL_FULL / DATA_ROOT / trainer.default_local_dir (upstream ships
#    "path/to/model" placeholders). DATA_ROOT is the pre-filtered copy
#    (prefilter_vespo_datasets.py + FILTER_MANIFEST.json), identical to the reference runs.
#
# 2. data.filter_overlong_prompts True -> False. The dataset is already prompt-length
#    filtered offline (dapo_math 1,791,700 -> 1,790,900 rows), so the in-run filter is
#    redundant work over 1.79 M rows. Same as the reference runs.
#
# 3. MATH-500 added to the validation set. The paper (main.tex:411) evaluates AIME 2024/2025,
#    AMC 2023 AND MATH-500; VESPO's own run script omits MATH-500, so the headline "Avg"
#    column cannot be computed without it. It is also the benchmark this whole investigation
#    is about (paper 84.8 vs migrated plateau ~73.7).
#
# 4. val_kwargs.n 4 -> ${VAL_N:-32}. main.tex:1366 reports avg@k with k=32 for AIME, 16 for
#    AMC, 4 for MATH-500; verl exposes a single val_kwargs.n, and avg@k is an unbiased
#    estimator of the single-sample pass rate for any k, so 32 covers all three and only
#    shrinks the error bar. The paper's metric is verl's `mean@k` (a bare key -- NOT
#    `best@k`, which is best-of-k and systematically optimistic).
#
# 5. trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-24} (NEW -- previously unbounded).
#    main.tex:1363 "Each run executes 1,500 gradient steps"; main.tex:1378 a rollout batch is
#    split into N=8 mini-batches, each one gradient step. So the target is 1500/8 = 187.5 -> 188
#    rollout batches. The value here is 24, NOT 188 -- read on, this is a trainer bug, measured.
#
#    recipe/vespo/code/trainer.py:103-114 computes
#        num_mini_batches         = (train_batch_size * rollout_n) // ppo_mini_batch_size
#                                 = (2048 * 8) // 256 = 64
#        policy_updates_per_batch = ppo_epochs * num_mini_batches = 64
#        total_policy_updates     = total_training_steps * policy_updates_per_batch
#    but ppo_mini_batch_size is in PROMPT units on the driver -- the worker multiplies it by
#    rollout.n before splitting (256 prompts -> 2048 sequences), so a rollout batch really holds
#    train_batch_size / ppo_mini_batch_size = 2048/256 = 8 optimizer steps. That 8 is this
#    script's own N, the N_8 in EXP_NAME, and the paper's N. The trainer's 64 is wrong by exactly
#    rollout.n.
#
#    OBSERVED on job pt-c0eqi5nx, not deduced: verl printed "Total training steps: 188", the tqdm
#    bar then read "1/12032", and rollout batch 0 emitted update_idx 0..7 / global_step 1..8 --
#    eight updates, not sixty-four.
#
#    is_last_step is `global_steps >= total_policy_updates` and global_steps advances 8 per batch,
#    so total_training_steps=188 would run 12032/8 = 1504 batches (capped by the 874-batch
#    dataloader) = 4.65x the paper. Pre-dividing by rollout.n fixes it: batches = TTS * 8.
#        TTS=23 -> 184 batches -> 1472 gradient steps (-1.9% vs 1500)
#        TTS=24 -> 192 batches -> 1536 gradient steps (+2.4%)   <- chosen; 188/8 = 23.5 is not an integer
#    Set TOTAL_TRAINING_STEPS=188 to reproduce the un-corrected 4.65x schedule.
#
# 6. test_freq 4 -> ${TEST_FREQ:-4} (same value; env-overridable) and
#    save_freq 1 -> ${SAVE_FREQ:-${TEST_FREQ:-4}}, plus +trainer.max_ckpt_to_keep=3.
#    test_freq=4 is UNCHANGED from the original script and matches the reference runs
#    (47 avg@32 validations over 188 batches, ~ +15% wall-clock: one validation =
#    600 x 32 = 19,200 generations ~ 1.17 batches of generation ~ 0.6 batches of wall-clock).
#    save_freq=1 IS changed, and it has to be: a 398 GiB checkpoint every batch wrote ~34 TiB
#    in 3.5 h on a PFS that is already 87% full. Aligning saves with validations keeps every
#    validated step recoverable at 1/4 the write volume.
#    WARNING: max_ckpt_to_keep is NOT honoured by this stack (measured: 10 checkpoints where 3
#    were configured). Disk is bounded in practice by tools/ckpt_janitor.py --keep 3.
#
# 7. gpu_memory_utilization 0.75 -> ${GPU_MEM_UTIL:-0.80}.  <-- READ THIS ONE.
#    Matches the reference runs. An earlier revision of this file set 0.60 "because the
#    original tree saves after validation and would OOM". THAT REASONING WAS WRONG HERE, and
#    the correction is worth recording because it is exactly the kind of finding that does not
#    survive being carried across stacks:
#
#    The save-after-validation OOM is real, but it is a property of the MODERN stack. There,
#    the fit loop calls update_weights(), which WAKES the rollout engine and leaves it awake
#    through validation and the save, so _save_checkpoint() runs against a vLLM holding
#    ~117 GiB (measured: 116.81 + 50.38 = 167.19 GiB vs a 139.80 GiB card, 210 OOMs in jobs
#    pt-wx1ewnu9 / pt-jbexb1fc). The migrated tree fixes it by restoring upstream's
#    save-while-asleep position.
#
#    THIS stack has no such window. There is no update_weights() in the fit loop at all --
#    weight sync happens inside the worker's sharding manager -- and every generation goes
#    through AgentLoopManager.generate_sequences(), which wakes the replicas on entry and
#    SLEEPS THEM AGAIN before returning (verl/experimental/agent_loop/agent_loop.py:938 wake,
#    :951 sleep; replica.sleep() -> vllm_async_server.py:565 -> a real vLLM sleep(level=1) /
#    worker.sleep, with free_cache_engine and enable_sleep_mode both defaulting True in
#    verl/workers/config/rollout.py:146,220). _validate() uses that same path
#    (verl/trainer/ppo/ray_trainer.py:650, async branch), so by the time the save at
#    recipe/vespo/code/trainer.py:395 runs, the engine is ASLEEP and the pool is unmapped.
#
#    Nor is the ordering a fork regression on this stack: this tree's OWN upstream
#    RayPPOTrainer.fit() validates at ray_trainer.py:1766 and saves at :1788 -- the same order
#    the override uses. method_diff.py confirms the two fit() bodies differ only in the critic
#    and multi-update calls, not in the validate/save sequence.
#
#    So 0.80 is not a risk here, and it is the value the reference runs used, which keeps the
#    comparison clean. Utilization sets throughput and OOM margin, never the objective.
#    GPU_MEM_UTIL=0.75 runs the original script's own value; 0.60 is available if a save ever
#    does run short.
#
# 8. EXP_SUFFIX / EXP_NAME. Runs that share an EXP_NAME share trainer.default_local_dir, and
#    resume_mode=auto then silently resumes one from the other, voiding the comparison.
#
# DELIBERATELY NOT CHANGED (differences from the migrated tree's script that are KEPT)
#   * reward_model.launch_reward_fn_async=True stays. The port dropped it as a dead key
#     (commit f121c43d) because modern verl removed it; on THIS stack the key exists
#     (verl/trainer/config/reward_model/reward_model.yaml:72) and is read only by the
#     experimental/ trainers, not by ISReshapeTrainer -- so it is inert here too, and
#     keeping it costs nothing while preserving the original invocation byte-for-byte.
#   * NNODES=8 (64 GPUs). The paper used 32 H20s (main.tex:411), but node count was measured
#     algorithm-neutral here (grad_norm agreeing to 0.04 sd across 8 vs 16 nodes), and
#     H200 != H20 so "32 GPUs" cannot be reproduced literally. Matches the reference runs.
#   * gbs 2048 / mbs 256 (N=8), (k,lambda) = (2.0,3.0) for A>0 and (3.0,2.0) for A<0,
#     16384 max sequence length, rollout.n=8, lr 1e-6, entropy_coeff 0, KL off, TP/PP/EP,
#     val temperature/top_p: all already match the paper and the reference runs.
# ============================================================================

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)

ALGO="vespo"
OBJECT="math"
DATASET="dapo_math"


MODEL_FULL="/mnt/public_02/lichang93/jd_b200/models/Qwen3-30B-A3B-Base"
MODEL="qwen3-30b-a3b"

# Data Configuration
DATA_ROOT="/mnt/public_02/lichang93/jd_b200/datasets/vespo_filtered"  # pre-filtered: prefilter_vespo_datasets.py + FILTER_MANIFEST.json
TRAIN_DATA_PATH="${DATA_ROOT}/${DATASET}/train.parquet"
# paper (main.tex:411) evaluates AIME24/25, AMC23 AND MATH-500
TEST_DATA_PATH="[${DATA_ROOT}/amc23/test.parquet,${DATA_ROOT}/aime25/test.parquet,${DATA_ROOT}/aime_2024/test.parquet,${DATA_ROOT}/math500/test.parquet]"

# Parallelism Configuration
PP=1
VPP=None
TP=2
EP=8
ETP=1
VLLM_INFER_TP=2

# Memory Configuration
offload=True
# 0.75 -> 0.80, matching the reference runs. This tree's engine is asleep at save time
# (agent_loop.py:951), so the modern stack's save-time OOM does not apply. See header note 7.
gpu_memory_utilization=${GPU_MEM_UTIL:-0.80}

# Batch Size Configuration
BATCH_SIZE=2048
MINI_BATCH=256
use_dynamic_bsz=True
micro_bs=2

N=$((BATCH_SIZE / MINI_BATCH))

# Sequence Length Configuration
max_prompt_length=1024
max_response_length=15360
actor_ppo_max_token_len=16384
infer_ppo_max_token_len=16384

# R2: enable routing replay
# R3: enable rollout routing replay
# If enabling R3, please set actor_rollout_ref.rollout.enable_rollout_routing_replay=True
# R3 example is based on vllm related pr https://github.com/vllm-project/vllm/pull/5322
ROUTING_REPLAY_MODE="disabled"

# Validation sample count. Also embedded in EXP_NAME: two runs differing only in
# val_kwargs.n MUST get different experiment names or they share default_local_dir and
# resume_mode=auto makes the second resume from the first.
VAL_N=${VAL_N:-32}

# VESPO parameters
K_POS=${K_POS:-2.0}
LAMBDA_POS=${LAMBDA_POS:-3.0}
K_NEG=${K_NEG:-3.0}
LAMBDA_NEG=${LAMBDA_NEG:-2.0}

PROJECT_NAME="vespo_experiments"
EXP_SUFFIX=${EXP_SUFFIX:-}
EXP_NAME="${ALGO}_${ROUTING_REPLAY_MODE}_${OBJECT}_${DATASET}_${MODEL}_${K_POS}_${LAMBDA_POS}_${K_NEG}_${LAMBDA_NEG}_N_${N}_orig_valn${VAL_N}${EXP_SUFFIX}"


# ============ Ray Configuration ============
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/recipe/vespo/run/runtime_env.yaml"}
NNODES=${NNODES:-8}  # 4 nodes (32 GPUs total)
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

# The ORIGINAL tree's recipe/vespo/run/runtime_env.yaml carries no WANDB_API_KEY (the migrated
# tree's copy has one baked in). Rather than edit a tracked file — which would break the
# "only this launcher differs from aa1f3045" invariant — inject the key into the SAME temp
# runtime_env the script already builds, from the pod environment (sco --env WANDB_API_KEY).
# runtime_env env_vars are what reach the ray workers, so this is the path that actually works.
if [ -n "${WANDB_API_KEY}" ]; then
    echo "[INFO] Injecting WANDB_API_KEY into runtime env"
    set_env_var "${TEMP_RUNTIME_ENV}" "WANDB_API_KEY" "${WANDB_API_KEY}"
else
    echo "[WARN] WANDB_API_KEY unset — wandb logging will fail; console logger still works"
fi

if [ -n "${WANDB_RUN_ID}" ]; then
    echo "[INFO] Resuming WANDB run: ${WANDB_RUN_ID} (resume=${WANDB_RESUME})"
    set_env_var "${TEMP_RUNTIME_ENV}" "WANDB_RUN_ID" "${WANDB_RUN_ID}"
    set_env_var "${TEMP_RUNTIME_ENV}" "WANDB_RESUME" "${WANDB_RESUME}"
else
    echo "[INFO] Starting new WANDB run"
    # Do nothing, or explicitly remove these keys
fi

# Use the modified temporary file
RUNTIME_ENV="${TEMP_RUNTIME_ENV}"


# Launch Training
# Using recipe.vespo.code.main_ppo with Megatron strategy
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
    reward_model.launch_reward_fn_async=True \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name="$EXP_NAME" \
    trainer.nnodes=$NNODES \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=False \
    trainer.default_local_dir=${CKPT_ROOT:-/mnt/public_02/lichang93/jd_b200/vespo_dev/VESPO_origin/origin_ops/checkpoints}/$PROJECT_NAME/$EXP_NAME \
    trainer.save_freq=${SAVE_FREQ:-${TEST_FREQ:-4}} \
    +trainer.max_ckpt_to_keep=3 \
    trainer.test_freq=${TEST_FREQ:-4} \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-24} \
    trainer.total_epochs=1 \
    trainer.balance_batch=False 2>&1