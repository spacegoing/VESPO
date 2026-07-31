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
VESPO PPO Trainer

Main entry point for VESPO experiments with Megatron/FSDP backend.

Features:
1. Per-update metrics tracking: Each optimizer.step() is logged as a separate step
2. Custom policy_loss support: Handles vespo config from core_algos.py
3. Compatible with vLLM async rollout mode

Re-based on the new upstream layout (``verl/trainer/main_ppo_v0.py`` +
engine-worker stack):
- Worker wiring mirrors ``main_ppo_v0.BaseTaskRunner``: the hybrid
  ActorRollout(Ref) role is served by a single engine worker class (VESPO's
  ISReshape variant for the actor/rollout role), the ref policy is fused into
  the same worker, and the critic uses the strategy-agnostic
  ``verl.workers.engine_workers.TrainingWorker``.
- Rewards are computed by the reward loop (``RewardLoopManager`` created in
  ``RayPPOTrainer.init_workers``); there is no ``reward_fn``/``val_reward_fn``
  trainer argument anymore. Legacy CLI keys (``custom_reward_function.*``,
  ``reward_model.*``) are migrated to the new ``reward.*`` namespace via
  ``migrate_legacy_reward_impl`` (the legacy trainer path does not do this
  itself - only ``fully_async_main`` does).

Usage:
    python3 -m recipe.vespo.code.main_ppo \\
        --config-path=../../../verl/trainer/config \\
        --config-name=ppo_megatron_trainer \\
        algorithm.adv_estimator=grpo \\
        actor_rollout_ref.actor.policy_loss.loss_mode=vespo \\
        ...
"""

import os
import socket

import hydra
import ray
from omegaconf import OmegaConf

from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.workers.config.actor import PolicyLossConfig

# Import VESPO custom trainer
from recipe.vespo.code.trainer import ISReshapeTrainer

# Import reward_loop_prime to register the "prime_loop" reward manager
# This must be done before the reward loop resolves reward manager classes
import recipe.vespo.code.reward_loop_prime  # noqa: F401

# Known fields in PolicyLossConfig dataclass - any other fields are custom loss configs
_POLICY_LOSS_KNOWN_FIELDS = frozenset(
    f.name for f in __import__("dataclasses").fields(PolicyLossConfig)
)


def _remove_custom_policy_loss_fields(config):
    """
    Temporarily remove custom policy_loss fields to avoid dataclass conversion errors.

    Returns dict of removed fields to be restored later.
    """
    custom_loss_configs = {}
    if hasattr(config.actor_rollout_ref.actor, 'policy_loss'):
        policy_loss = config.actor_rollout_ref.actor.policy_loss
        all_keys = list(policy_loss.keys()) if hasattr(policy_loss, 'keys') else []
        custom_keys = [k for k in all_keys if k not in _POLICY_LOSS_KNOWN_FIELDS]

        if custom_keys:
            OmegaConf.set_struct(policy_loss, False)
            from omegaconf import open_dict
            with open_dict(policy_loss):
                for key in custom_keys:
                    custom_loss_configs[key] = policy_loss[key]
                    del policy_loss[key]
    return custom_loss_configs


def _restore_custom_policy_loss_fields(config, custom_loss_configs):
    """Restore previously removed custom policy_loss fields."""
    if custom_loss_configs:
        OmegaConf.set_struct(config.actor_rollout_ref.actor.policy_loss, False)
        from omegaconf import open_dict
        with open_dict(config.actor_rollout_ref.actor.policy_loss):
            for key, value in custom_loss_configs.items():
                config.actor_rollout_ref.actor.policy_loss[key] = value
        OmegaConf.set_struct(config.actor_rollout_ref.actor.policy_loss, True)


@hydra.main(config_path="../../../verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_is_reshape_ppo(config)


def run_is_reshape_ppo(config) -> None:
    """Run PPO training with VESPO - uses same structure as official main_ppo."""
    # Migrate legacy reward keys (custom_reward_function.*, reward_model.*) to the
    # new reward.* namespace consumed by RewardLoopManager / RayPPOTrainer.
    # NOTE: this deletes config.reward_model / config.custom_reward_function /
    # config.sandbox_fusion, mirroring verl.experimental.fully_async_policy.fully_async_main.
    config = migrate_legacy_reward_impl(config)

    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env(config)
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        if config.transfer_queue.enable:
            runtime_env_vars = runtime_env_kwargs.get("env_vars", {})
            runtime_env_vars["TRANSFER_QUEUE_ENABLE"] = "1"
            runtime_env_kwargs["env_vars"] = runtime_env_vars

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")

        ray_init_dict = OmegaConf.to_container(ray_init_kwargs)

        is_ray_job = os.environ.get('RAY_JOB_ID') is not None
        has_ray_address_env = os.environ.get('RAY_ADDRESS') is not None
        has_address = 'address' in ray_init_dict and ray_init_dict['address'] is not None

        if is_ray_job or has_ray_address_env or has_address:
            print("Connecting to existing Ray cluster, not setting object_store_memory")
            ray.init(**ray_init_dict)
        else:
            print("Starting new Ray cluster with object_store_memory")
            ray.init(**ray_init_dict, object_store_memory=536870912000)

    task_runner_class = ray.remote(num_cpus=1)(TaskRunner)
    runner = task_runner_class.remote()
    ray.get(runner.run.remote(config))


class TaskRunner:
    """Task runner for VESPO training - mirrors main_ppo_v0.BaseTaskRunner wiring."""

    def __init__(self):
        self.role_worker_mapping = {}
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """Add actor rollout worker based on the actor strategy."""
        from verl.single_controller.ray import RayWorkerGroup

        # VESPO is a Megatron recipe: the paper's model is Qwen3-30B-A3B (MoE, EP=8), which
        # needs expert parallelism. The FSDP variant that the 2026-01 fork carried was built on
        # verl.workers.fsdp_workers.AsyncActorRolloutRefWorker, a class upstream has since
        # deleted, so it could only ever be an import-safe stub that raises on use — say so here
        # instead of shipping the stub.
        if config.actor_rollout_ref.actor.strategy == "megatron":
            from recipe.vespo.code.megatron_workers import ISReshapeMegatronActorRolloutRefWorker
            actor_rollout_cls = ISReshapeMegatronActorRolloutRefWorker
        else:
            raise NotImplementedError(
                f"VESPO supports actor.strategy=megatron only; got "
                f"{config.actor_rollout_ref.actor.strategy!r}."
            )

        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        # Ref policy is fused into ActorRolloutRefWorker unless LoRA is used with a dedicated ref model.
        if need_reference_policy(config) and not ref_in_actor:
            role = Role.ActorRolloutRef
        else:
            role = Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
        self.mapping[role] = "global_pool"
        return actor_rollout_cls, RayWorkerGroup

    def add_critic_worker(self, config):
        """Add critic worker to role mapping using the unified model engine implementation."""
        if not need_critic(config):
            return

        from verl.workers.engine_workers import TrainingWorker

        # The model-engine TrainingWorker handles all critic backends (fsdp/fsdp2/megatron/...)
        # internally based on ``config.critic.strategy``.
        self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
        self.mapping[Role.Critic] = "global_pool"

    def add_reward_model_resource_pool(self, config):
        """Add reward model resource pool if enabled.

        We do not use reward model workers, so we only register the reward model
        in the resource pool mapping (reward model rollout is managed by the
        RewardLoopManager inside the trainer).
        """
        if config.reward.reward_model.enable:
            if config.reward.reward_model.enable_resource_pool:
                self.mapping[Role.RewardModel] = "reward_pool"
            else:
                self.mapping[Role.RewardModel] = "global_pool"

    def init_resource_pool_mgr(self, config):
        """Initialize resource pool manager."""
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
        return resource_pool_manager

    def run(self, config):
        """Execute the main PPO training workflow."""
        from pprint import pprint
        from verl.utils.fs import copy_to_local

        # Re-run the registry side-effect imports INSIDE the actor process.
        #
        # This is not redundant with the module-level imports at the top of this file.
        # The driver starts as `python3 -m recipe.vespo.code.main_ppo`, so this module is
        # `__main__`; cloudpickle then serialises TaskRunner **by value** (it cannot pickle
        # a class from `__main__` by reference), and the actor process therefore never
        # imports the module and never executes its top-level imports. The registries in
        # the actor come up empty, and `RewardLoopManager.__init__` ->
        # `resolve_reward_manager_cls` dies with
        #   ValueError: Unknown reward manager: prime_loop
        # (observed on rldev job pt-xd0vrh2g; the traceback's `repr=<main_ppo.TaskRunner ...>`
        # — module "main_ppo", not "recipe.vespo.code.main_ppo" — is the by-value tell).
        #
        # Registering here covers the driver-side resolution. Engine/actor worker processes
        # get their registrations independently: the worker class is imported by reference
        # from recipe.vespo.code.megatron_workers (which imports core_algos), and reward
        # worker processes load recipe/vespo/code/reward_function.py (which imports
        # reward_loop_prime).
        import recipe.vespo.code.core_algos  # noqa: F401
        import recipe.vespo.code.reward_loop_prime  # noqa: F401

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # Temporarily remove custom policy_loss fields to avoid dataclass conversion errors
        custom_loss_configs = _remove_custom_policy_loss_fields(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        self.add_reward_model_resource_pool(config)

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        # Restore custom policy_loss fields after validation
        _restore_custom_policy_loss_fields(config, custom_loss_configs)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn

        # Create training and validation datasets.
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # Use ISReshapeTrainer for per-update metrics logging
        trainer = ISReshapeTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
