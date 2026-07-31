# Copyright 2024 VESPO Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
VESPO Trainer

Custom trainer that logs metrics at each policy update step.

This is re-based on the NEW upstream ``verl/trainer/ppo/ray_trainer.py``
(engine-worker stack: ``ActorRolloutRefWorker`` + ``TrainingWorker``). Compared
to the pre-migration fork, the fit loop now inherits upstream's new dataflow:
rewards are computed by the reward loop during rollout and extracted via
``extract_reward`` (``compute_reward``/``compute_reward_async`` no longer
exist), actor/critic/ref/log-prob calls go through the tensordict-based
``_update_actor``/``_update_critic``/``_compute_ref_log_prob``/
``_compute_old_log_prob`` helpers, and rollout weight sync is driven by
``self.checkpoint_manager.update_weights`` / ``sleep_replicas``.

Step counting (VESPO semantics, unchanged):
- global_steps: counts policy updates (mini_batch optimizer steps)
- rollout_batch_idx: counts rollout batches (used for val/save frequency)

Frequency settings:
- test_freq: based on rollout batch count (rollout_batch_idx), same as original RayPPOTrainer
- save_freq: based on rollout batch count (rollout_batch_idx), same as original RayPPOTrainer

Metric logging:
- Each policy update is logged as a separate step for fine-grained analysis
- Per-update metrics are produced by the worker (``__update_metrics__`` inside
  the actor metrics dict, see recipe/vespo/code/megatron_workers.py)
"""

import os
import uuid
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    ResourcePoolManager,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
    compute_spec_decode_metrics,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.skip.skip_manager import SkipManager
from verl.utils.tracking import Tracking

__all__ = ["ISReshapeTrainer", "ResourcePoolManager"]


class ISReshapeTrainer(RayPPOTrainer):
    """
    Custom trainer for VESPO experiments.

    Key difference from RayPPOTrainer:
    - Logs metrics at each policy update (optimizer step), not just each batch
    - global_steps counts policy updates for fine-grained metric logging
    - val/save frequency still based on rollout batch count (same as original)
    """

    def _policy_updates_per_batch(self) -> int:
        """Number of optimizer steps per rollout batch.

        NOTE (new engine-worker stack): ``_update_actor`` multiplies
        ``actor.ppo_mini_batch_size`` by ``rollout.n`` before dispatch, i.e.
        ``ppo_mini_batch_size`` is measured in *prompts* (pre-repeat), while
        each dataloader iteration yields ``gen_batch_size`` prompts. Hence the
        number of mini-batches per rollout batch is
        ``gen_batch_size // ppo_mini_batch_size`` (rollout_n cancels out).
        """
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        gen_batch_size = self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size
        num_mini_batches = gen_batch_size // ppo_mini_batch_size
        assert num_mini_batches >= 1, (
            f"gen_batch_size ({gen_batch_size}) must be >= actor.ppo_mini_batch_size ({ppo_mini_batch_size})"
        )
        return ppo_epochs * num_mini_batches

    def _load_checkpoint(self):
        """Same as upstream ``RayPPOTrainer._load_checkpoint`` except the
        epoch-boundary check for the dataloader state.

        VESPO's ``global_steps`` counts *policy updates*, while upstream
        assumes rollout-batch units. The dataloader state is saved/consumed in
        rollout-batch units, so the "at epoch boundary" test must compare
        against ``len(dataloader) * policy_updates_per_batch`` in update units.
        """
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)

        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            # VESPO: global_steps counts policy updates -> convert steps/epoch to update units
            steps_per_epoch = len(self.train_dataloader) * self._policy_updates_per_batch()
            at_epoch_boundary = steps_per_epoch > 0 and self.global_steps % steps_per_epoch == 0
            if at_epoch_boundary:
                print(
                    f"Skipping dataloader state restore: global_steps={self.global_steps} "
                    f"is at an epoch boundary (steps_per_epoch={steps_per_epoch} policy updates). "
                    f"The saved state marks the dataloader as exhausted. "
                    f"Next epoch will iterate from scratch."
                )
            else:
                dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
                self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    @staticmethod
    def _rename_update_metrics(update_metrics: dict) -> dict:
        """Apply the same key renaming as ``RayPPOTrainer._update_actor`` so
        per-update metric keys match the batch-level actor metric keys."""
        renamed = rename_dict(dict(update_metrics), "actor/")
        if "actor/mfu" in renamed:
            renamed["perf/mfu/actor"] = renamed.pop("actor/mfu")
        return renamed

    def fit(self):
        """
        Training loop with per-policy-update step counting.

        Each policy update (optimizer step on a mini_batch) is counted as a
        separate global_step, allowing visualization of how metrics evolve
        during training.

        val/save frequency is based on rollout batch count (rollout_batch_idx).
        """
        if self._dump_executor._shutdown:
            self._init_dump_executor()

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0  # Counts policy updates (NOT rollout batches)

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        policy_updates_per_batch = self._policy_updates_per_batch()
        # Total rollout batches for the entire training (upstream semantics)
        total_rollout_batches = self.total_training_steps
        # Total policy updates
        total_policy_updates = total_rollout_batches * policy_updates_per_batch

        # Resume from checkpoint: calculate current batch_idx from global_steps
        current_batch_idx = self.global_steps // policy_updates_per_batch
        current_epoch = current_batch_idx // len(self.train_dataloader)

        SkipManager.init(self.config)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self._shutdown_dump_executor()
                return

        # add tqdm
        progress_bar = tqdm(total=total_policy_updates, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0
        rollout_batch_idx = current_batch_idx  # Counts rollout batches (for val/save freq)

        SkipManager.set_step(self.global_steps)

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                batch_metrics = {}  # Metrics computed once per batch (rollout, reward, etc.)
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                rollout_n = self.config.actor_rollout_ref.rollout.n
                gen_batch_output = gen_batch.repeat(repeat_times=rollout_n, interleave=True)

                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    # NOTE: REMAX needs one sampled rollout plus one greedy baseline per prompt.
                    # Keep them in a single agent-loop/vLLM request to avoid sending a second
                    # rollout after replicas have been put to sleep, which can leave async vLLM
                    # engines in an invalid state for multi-turn agent workloads.
                    gen_batch_output.non_tensor_batch["__do_sample__"] = np.ones(len(gen_batch_output), dtype=bool)
                    gen_baseline_batch = gen_batch.slice(0, None)
                    gen_baseline_batch.non_tensor_batch["__do_sample__"] = np.zeros(len(gen_baseline_batch), dtype=bool)
                    combined_gen_batch = DataProto.concat([gen_batch_output, gen_baseline_batch])
                    num_sampled_prompts = len(gen_batch_output)
                else:
                    combined_gen_batch = gen_batch_output
                    num_sampled_prompts = len(gen_batch_output)

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.llm_server_manager.start_profile()
                        combined_gen_output = self.async_rollout_manager.generate_sequences(combined_gen_batch)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.llm_server_manager.stop_profile()

                        timing_raw.update(combined_gen_output.meta_info["timing"])
                        combined_gen_output.meta_info.pop("timing", None)

                    gen_batch_output = combined_gen_output.slice(0, num_sampled_prompts)
                    if "__do_sample__" in gen_batch_output.non_tensor_batch:
                        gen_batch_output.pop(non_tensor_batch_keys=["__do_sample__"])

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        gen_baseline_output = combined_gen_output.slice(num_sampled_prompts, None)
                        if "__do_sample__" in gen_baseline_output.non_tensor_batch:
                            gen_baseline_output.pop(non_tensor_batch_keys=["__do_sample__"])

                        if self.use_rm and "rm_scores" not in gen_baseline_output.batch.keys():
                            baseline_reward = self._compute_reward_colocate(gen_baseline_output)
                            gen_baseline_output = gen_baseline_output.union(baseline_reward)

                        reward_baseline_tensor = gen_baseline_output.batch["rm_scores"].sum(dim=-1)
                        batch.batch["reward_baselines"] = reward_baseline_tensor

                        del gen_baseline_output
                    del combined_gen_batch, combined_gen_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=rollout_n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=batch_metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all

                    # Compute reward (once per batch). In the new stack the reward loop
                    # computes rm_scores during/right after rollout; here we only extract them.
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(batch)
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            batch_metrics.update(old_log_prob_metrics)
                            # ---- WSPO DUMP HOOK (additive; no effect on training) ----
                            # PURPOSE: per-trajectory entropy for the WSPO dump. `entropys`
                            #   is popped on the next line, so this is the last point it
                            #   exists; the advantage runs ~60 lines later and cannot see it.
                            # INTERACTION: reads `entropys` and `response_masks` only, and
                            #   writes solely into the WSPO recipe's module slot. Nothing is
                            #   added to `old_log_prob`, the batch, or the trainer's metrics.
                            # NON-INTERFERENCE: `entropy_agg` / `actor/entropy` above are
                            #   computed before this and are untouched; the pop below is
                            #   unchanged, so the batch reaching the loss is bit-identical.
                            #   Gated on adv_estimator=="wspo", so inert for every VeSPO run.
                            if str(self.config.algorithm.adv_estimator) == "wspo":
                                try:
                                    from recipe.wspo.code import core_algos as _wspo_ca
                                    _em = response_masks.to(entropys.dtype)
                                    _wspo_ca.set_traj_extra(
                                        # global_steps lives on gen_batch.meta_info,
                                        # not batch.meta_info, so the driver-side read
                                        # cannot see it; this hook has `self`.
                                        gstep=int(self.global_steps),
                                        entropy_traj=(
                                            (entropys * _em).sum(-1) / _em.sum(-1).clamp(min=1)
                                        ).detach().float().cpu().numpy()
                                    )
                                except Exception:
                                    pass   # observation must never break training
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                batch_metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'
                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref_log_prob", timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            batch_metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            batch_metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic (once per batch, before actor updates)
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        batch_metrics.update(critic_output_metrics)

                    # Now do PPO updates - each policy update is a separate logged step
                    if self.config.trainer.critic_warmup > (rollout_batch_idx + 1):
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                        actor_output = None
                    else:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        # ---- EARLY CHECKPOINT SAVE (opt-in: VESPO_SAVE_BEFORE_WEIGHT_SYNC=1) ----
                        # WHY HERE: this is the only point in the iteration where the rollout
                        # engine is asleep AND the Megatron params are already resident on GPU.
                        #   line ~311  sleep_replicas() after generate_sequences -> vLLM ~6 GiB
                        #              (vLLM's own log: "Sleep mode freed 103.83 GiB ... 5.9 GiB
                        #               still in use"), so ~134 GiB is free here.
                        #   line ~517  _update_actor() just ran, so buffer.param_data is non-empty
                        #              and load_megatron_model_to_gpu() short-circuits on
                        #              `if buffer.param_data.storage().size() == 0` -- the 16.9 GiB
                        #              CPU->GPU restore does not happen at all.
                        #   line ~520  update_weights() below wakes the engine immediately after,
                        #              so the "awake before the next generate_sequences" invariant
                        #              is preserved with no new sleep/wake call. (An earlier attempt
                        #              that slept around the LATE save broke exactly that invariant.)
                        # The default (late) save at ~line 655 runs with vLLM awake (~104 GiB
                        # torch-reserved) and must reload 16.9 GiB, which is the OOM.
                        if os.environ.get("VESPO_SAVE_BEFORE_WEIGHT_SYNC", "1") != "0":
                            _upb = self._policy_updates_per_batch()
                            _will_be_last = (self.global_steps + _upb) >= total_policy_updates
                            if self.config.trainer.save_freq > 0 and (
                                _will_be_last or rollout_batch_idx % self.config.trainer.save_freq == 0
                            ):
                                with marked_timer("save_checkpoint", timing_raw, color="green"):
                                    # name the checkpoint with the POST-update step so the
                                    # global_step_N directories match the late-save numbering
                                    # and resume_mode=auto stays compatible.
                                    _gs = self.global_steps
                                    self.global_steps = _gs + _upb
                                    try:
                                        print(f"[VESPO-CKPT] early save at step={self.global_steps} "
                                              f"(rollout engine asleep, params resident)", flush=True)
                                        self._save_checkpoint()
                                    finally:
                                        self.global_steps = _gs

                        # update weights from trainer to rollout
                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # Compute batch-level metrics after step timing is complete
                batch_metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            batch_metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            batch_metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            batch_metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            batch_metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                batch_metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                batch_metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics (grad norm is tracked per-update, not per-batch)
                batch_metrics.update(compute_variance_proxy_metrics(batch=batch))
                # Per-request spec decode metrics.
                batch_metrics.update(
                    compute_spec_decode_metrics(
                        batch.non_tensor_batch.get("spec_num_draft_tokens", None),
                        batch.non_tensor_batch.get("spec_num_accepted_tokens", None),
                        batch.non_tensor_batch.get("spec_num_verify_steps", None),
                    )
                )

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # Handle per-policy-update metrics logging
                if actor_output is not None:
                    actor_metrics = actor_output.meta_info["metrics"]

                    # Extract per-update metrics BEFORE reduce_metrics (it cannot
                    # reduce a list of dicts). The worker ships them inside the
                    # metrics dict under "__update_metrics__" (renamed to
                    # "actor/__update_metrics__" by _update_actor's rename_dict).
                    all_update_metrics = actor_metrics.pop("actor/__update_metrics__", None)
                    if all_update_metrics is None:
                        all_update_metrics = actor_metrics.pop("__update_metrics__", [])

                    # Aggregated (batch-level) actor metrics
                    actor_output_metrics = reduce_metrics(actor_metrics)
                    actor_output_metrics = {k: v for k, v in actor_output_metrics.items() if not k.startswith("__")}

                    if all_update_metrics:
                        # Log each policy update as a separate step
                        for update_idx, update_metrics in enumerate(all_update_metrics):
                            step_metrics = {}

                            # Add batch-level metrics only at first update of this batch
                            if update_idx == 0:
                                step_metrics.update(batch_metrics)

                            # Add update-level metrics (filter out internal keys),
                            # renamed exactly like the batch-level actor metrics
                            update_metrics = self._rename_update_metrics(update_metrics)
                            for key, value in update_metrics.items():
                                if not key.startswith("__"):
                                    step_metrics[key] = value

                            # Add training info
                            step_metrics["training/global_step"] = self.global_steps
                            step_metrics["training/rollout_batch_idx"] = rollout_batch_idx
                            step_metrics["training/epoch"] = epoch
                            step_metrics["training/update_idx"] = update_idx

                            logger.log(data=step_metrics, step=self.global_steps)
                            progress_bar.update(1)
                            self.global_steps += 1

                        # Check for last step (based on policy updates)
                        is_last_step = self.global_steps >= total_policy_updates
                    else:
                        # Fallback: For standard actors that don't return per-update metrics
                        # Log each policy update with the same aggregated actor metrics
                        for update_idx in range(policy_updates_per_batch):
                            step_metrics = {}

                            if update_idx == 0:
                                step_metrics.update(batch_metrics)

                            step_metrics.update(actor_output_metrics)

                            step_metrics["training/global_step"] = self.global_steps
                            step_metrics["training/rollout_batch_idx"] = rollout_batch_idx
                            step_metrics["training/epoch"] = epoch
                            step_metrics["training/update_idx"] = update_idx

                            logger.log(data=step_metrics, step=self.global_steps)
                            progress_bar.update(1)
                            self.global_steps += 1

                        is_last_step = self.global_steps >= total_policy_updates
                else:
                    # Critic warmup - just count steps without logging metrics
                    for _ in range(policy_updates_per_batch):
                        progress_bar.update(1)
                        self.global_steps += 1
                    is_last_step = self.global_steps >= total_policy_updates

                SkipManager.set_step(self.global_steps)

                # Increment rollout batch counter
                rollout_batch_idx += 1

                # Validation check after each rollout batch (based on rollout_batch_idx)
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or rollout_batch_idx % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    logger.log(data=val_metrics, step=self.global_steps)

                # Checkpointing check after each rollout batch (based on rollout_batch_idx)
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                if (
                    os.environ.get("VESPO_SAVE_BEFORE_WEIGHT_SYNC", "1") == "0"
                    and self.config.trainer.save_freq > 0
                    and (
                        is_last_step
                        or rollout_batch_idx % self.config.trainer.save_freq == 0
                        or esi_close_to_expiration
                    )
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        # VESPO_MEM_SNAPSHOT=1: dump a torch memory snapshot on ANY failure in the
                        # save path. An earlier handler wrapped only buffer.param_data.resize_(),
                        # but the observed OOM landed on a 594 MiB allocation later in checkpoint
                        # writing, so it never fired. Wrap the whole block instead.
                        if os.environ.get("VESPO_MEM_SNAPSHOT") == "1":
                            try:
                                import torch as _t
                                _t.cuda.memory._record_memory_history(max_entries=200000)
                            except Exception as _e:
                                print(f"[VESPO-CKPT] record_memory_history failed: {_e}", flush=True)
                        # Drain in-flight rollout requests before saving.
                        #
                        # NOTE: release_kv_cache_replicas() does NOT free GPU memory. Its engine-side
                        # implementation is an empty stub with a "TODO: support true release of
                        # kv_cache" (verl/workers/rollout/vllm_rollout/vllm_async_server.py:835-845),
                        # so it only drains requests; the "kv released in 0.0s" below is a no-op
                        # timing, not evidence of a release. Kept because draining before a save is
                        # still correct, and so the pair is already wired if upstream implements it.
                        #
                        # What actually prevents the save-time OOM at megatron_utils.py:641 is the
                        # permanent headroom from rollout.gpu_memory_utilization=0.60 -- see the long
                        # comment in recipe/vespo/run/sync/vespo_paper_N_8.sh. Do NOT substitute
                        # sleep_replicas()/wake_up_replicas() here: sleep frees the weights too and
                        # wake_up_replicas() has zero callers anywhere in verl; using it wedged all
                        # three runs on 2026-07-30 (save completed, iteration never finished).
                        import time as _t
                        _t0 = _t.time()
                        self.checkpoint_manager.release_kv_cache_replicas()
                        print(f"[VESPO-CKPT] step={self.global_steps} requests drained; saving", flush=True)
                        try:
                            self._save_checkpoint()
                        except Exception:
                            if os.environ.get('VESPO_MEM_SNAPSHOT') == '1':
                                try:
                                    import torch as _t
                                    _pth = os.environ.get('VESPO_SNAPSHOT_DIR', '/tmp') + f'/oom_driver_step{self.global_steps}.pickle'
                                    _t.cuda.memory._dump_snapshot(_pth)
                                    print(f'[VESPO-CKPT] snapshot -> {_pth} (open at https://pytorch.org/memory_viz)', flush=True)
                                except Exception as _e:
                                    print(f'[VESPO-CKPT] snapshot dump failed: {_e}', flush=True)
                            raise
                        print(f"[VESPO-CKPT] step={self.global_steps} save done at {_t.time()-_t0:.1f}s", flush=True)
                        self.checkpoint_manager.resume_kv_cache_replicas()
                        print(f"[VESPO-CKPT] step={self.global_steps} save block total {_t.time()-_t0:.1f}s", flush=True)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    self._shutdown_dump_executor()
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)

        # Ensure dump executor is shut down when training loop ends without reaching is_last_step
        self._shutdown_dump_executor()
