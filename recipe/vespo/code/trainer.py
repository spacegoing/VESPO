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
VESPO Trainer — per-policy-update metric logging on top of ``RayPPOTrainer``.

WHY THIS SUBCLASS EXISTS
------------------------
VESPO's claims are about *how the gradient behaves across the mini-batch updates
inside one rollout batch* (phi(w_seq), w_seq spread, grad norm). Upstream's
``fit()`` logs one point per rollout batch, which averages exactly the axis VESPO
studies away. This subclass therefore redefines the logging unit:

  * ``self.global_steps``  counts POLICY UPDATES (optimizer steps on a mini-batch)
  * ``rollout_batch_idx``  counts ROLLOUT BATCHES, and drives test_freq / save_freq
    exactly as upstream's ``global_steps`` does.

The per-update metric dicts are produced worker-side by
``recipe/vespo/code/megatron_workers.py`` (``ISReshapeTrainingWorker`` hooks
``train_batch``) and travel back inside the actor metrics dict under
``__update_metrics__``.

THE ONLY CONTROL-FLOW DELTA VS UPSTREAM IS THE STEP COUNTING
------------------------------------------------------------
This file is rebuilt on today's ``RayPPOTrainer.fit()`` (verl/trainer/ppo/
ray_trainer.py). In particular the checkpoint save keeps UPSTREAM'S POSITION in
the iteration — after ``_update_actor()``, while the rollout engine is still
asleep from the post-generation ``sleep_replicas()``, and before
``update_weights()`` wakes it:

    _update_actor -> _save_checkpoint -> update_weights -> _validate

The 2026-01 fork moved the save to the end of the iteration, i.e. AFTER
``_validate()``, where vLLM is awake and holds ~117 GiB; the parameter restore in
``load_megatron_model_to_gpu()`` then cannot fit on a 139.8 GiB card and the run
dies with a CUDA OOM once responses lengthen. That regression was invisible to
``git diff`` (the override lives in a different file than the method it replaces).
Verify the ordering after any edit to this file with:

    python3 recipe/vespo/tools/method_diff.py \\
        verl/trainer/ppo/ray_trainer.py RayPPOTrainer     fit \\
        recipe/vespo/code/trainer.py    ISReshapeTrainer  fit

The expected output is an EMPTY control-flow diff.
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
    """RayPPOTrainer whose logging unit is the policy update, not the rollout batch."""

    def _policy_updates_per_batch(self) -> int:
        """Number of optimizer steps per rollout batch.

        ``_update_actor`` multiplies ``actor.ppo_mini_batch_size`` by ``rollout.n``
        before dispatch, i.e. ``ppo_mini_batch_size`` is measured in *prompts*
        (pre-repeat), while each dataloader iteration yields ``gen_batch_size``
        prompts. The number of mini-batches per rollout batch is therefore
        ``gen_batch_size // ppo_mini_batch_size`` (rollout.n cancels out).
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
        """Upstream ``RayPPOTrainer._load_checkpoint`` with ONE change: the
        epoch-boundary test for the dataloader state.

        ``global_steps`` counts policy updates here, while upstream assumes
        rollout-batch units. The dataloader state is saved and consumed in
        rollout-batch units, so "at an epoch boundary" must compare against
        ``len(dataloader) * policy_updates_per_batch``.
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
        """Apply the same key renaming as ``RayPPOTrainer._update_actor`` so that
        per-update metric keys line up with the batch-level actor metric keys."""
        renamed = rename_dict(dict(update_metrics), "actor/")
        if "actor/mfu" in renamed:
            renamed["perf/mfu/actor"] = renamed.pop("actor/mfu")
        return renamed

    def fit(self):
        """Upstream's PPO loop, logging one step per POLICY UPDATE.

        Differences from ``RayPPOTrainer.fit`` — all of them step counting:
          1. ``global_steps`` advances by ``policy_updates_per_batch`` per rollout
             batch instead of by 1, and the tqdm total is in the same unit.
          2. ``rollout_batch_idx`` (1-based at the point of use) drives test_freq
             and save_freq, keeping upstream's per-rollout-batch cadence.
          3. Batch-level metrics are logged with the first update of the batch;
             every update also logs its own actor metrics.
        The order of the dataflow calls is upstream's, unchanged.
        """
        if self._dump_executor._shutdown:
            self._init_dump_executor()

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0  # VESPO: counts POLICY UPDATES, not rollout batches

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        # VESPO: convert between the two units once, here.
        policy_updates_per_batch = self._policy_updates_per_batch()
        total_policy_updates = self.total_training_steps * policy_updates_per_batch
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
        rollout_batch_idx = current_batch_idx  # VESPO: counts rollout batches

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
                # VESPO: named `batch_metrics` (not `metrics`) because they are logged
                # once, with the FIRST update of this batch, while the per-update actor
                # metrics are logged with every update.
                batch_metrics = {}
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

                # VESPO: upstream's `is_last_step = self.global_steps >= self.total_training_steps`
                # in update units. This batch contributes `policy_updates_per_batch` updates, so it
                # is the last one iff those updates reach the total.
                is_last_step = (self.global_steps + policy_updates_per_batch) > total_policy_updates
                # VESPO: 1-based rollout-batch number, the unit test_freq/save_freq are expressed
                # in. Used for BOTH so that every validation has a co-located checkpoint.
                batch_number = rollout_batch_idx + 1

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
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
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
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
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
                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        batch_metrics.update(critic_output_metrics)

                    # implement critic warmup
                    # VESPO: critic_warmup is a number of ROLLOUT BATCHES, so compare against
                    # batch_number, not against the (policy-update) global_steps.
                    if self.config.trainer.critic_warmup >= batch_number:
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                        actor_output = None
                    else:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        # Save conditions, upstream's, with save_freq counted in rollout batches.
                        #
                        # POSITION IS LOAD-BEARING: here the rollout engine is still asleep from
                        # sleep_replicas() above (~6 GiB resident) and _update_actor() has just
                        # left the Megatron params on the GPU, so the save neither competes with
                        # vLLM's pool nor pays the CPU->GPU restore. update_weights() below wakes
                        # the engine again immediately. Moving this block after _validate() is the
                        # 2026-01 fork's OOM.
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or batch_number % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                # VESPO: name the directory with the POST-update step number, so
                                # global_step_N contains the weights produced by N updates and
                                # _load_checkpoint()'s `global_steps // policy_updates_per_batch`
                                # resumes on the following rollout batch.
                                _gs = self.global_steps
                                self.global_steps = _gs + policy_updates_per_batch
                                try:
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

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # ---- batch-level metrics (logged once, with the first update) ----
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
                # VESPO: no gradient_norm here — grad norm is a per-UPDATE quantity and is
                # logged with each update below, so a batch-level value would be a mean of
                # exactly the axis this recipe measures.
                batch_metrics.update(compute_variance_proxy_metrics(batch=batch))
                # Per-request spec decode metrics.
                batch_metrics.update(
                    compute_spec_decode_metrics(
                        batch.non_tensor_batch.get("spec_num_draft_tokens", None),
                        batch.non_tensor_batch.get("spec_num_accepted_tokens", None),
                        batch.non_tensor_batch.get("spec_num_verify_steps", None),
                    )
                )

                # ---- per-policy-update logging (this is what the subclass exists for) ----
                if actor_output is not None:
                    actor_metrics = actor_output.meta_info["metrics"]

                    # Extract per-update metrics BEFORE reduce_metrics (which cannot reduce a
                    # list of dicts). ISReshapeTrainingWorker ships them inside the metrics dict
                    # under "__update_metrics__"; _update_actor's rename_dict prefixes it.
                    all_update_metrics = actor_metrics.pop("actor/__update_metrics__", None)
                    if all_update_metrics is None:
                        all_update_metrics = actor_metrics.pop("__update_metrics__", [])

                    # Aggregated (batch-level) actor metrics — upstream's view, kept as the
                    # fallback for actors that do not report per-update metrics.
                    actor_output_metrics = reduce_metrics(actor_metrics)
                    actor_output_metrics = {k: v for k, v in actor_output_metrics.items() if not k.startswith("__")}
                else:
                    all_update_metrics, actor_output_metrics = [], {}

                for update_idx in range(policy_updates_per_batch):
                    step_metrics = {}
                    if update_idx == 0:
                        step_metrics.update(batch_metrics)
                    if update_idx < len(all_update_metrics):
                        for key, value in self._rename_update_metrics(all_update_metrics[update_idx]).items():
                            if not key.startswith("__"):
                                step_metrics[key] = value
                    elif actor_output is not None:
                        # Fallback: actor without per-update metrics -> same aggregate each time.
                        step_metrics.update(actor_output_metrics)
                    step_metrics["training/global_step"] = self.global_steps
                    step_metrics["training/rollout_batch_idx"] = rollout_batch_idx
                    step_metrics["training/epoch"] = epoch
                    step_metrics["training/update_idx"] = update_idx

                    if actor_output is not None:
                        logger.log(data=step_metrics, step=self.global_steps)
                    progress_bar.update(1)
                    self.global_steps += 1

                SkipManager.set_step(self.global_steps)
                rollout_batch_idx += 1

                # validate — upstream's condition, with test_freq counted in rollout batches
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or batch_number % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    # VESPO: logged on its own — this batch's metrics were already emitted by
                    # the per-update loop above and wandb rejects a second write to a past step.
                    logger.log(data=val_metrics, step=self.global_steps)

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
