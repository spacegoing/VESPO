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
VESPO Megatron Workers (re-based on the engine-worker stack)

Extends veRL's new unified engine workers for VESPO experiments with
per-policy-update metrics tracking.

Re-base notes (old deleted stack -> new engine stack):
- ``verl.workers.megatron_workers.AsyncActorRolloutRefWorker`` ->
  ``verl.workers.engine_workers.ActorRolloutRefWorker`` (hybrid worker; the
  inner actor is a ``verl.workers.engine_workers.TrainingWorker`` created via
  the ``actor_worker_cls`` class attribute).
- ``MegatronPPOActor.update_policy(dataloader)`` (monkey-patched before) ->
  ``TrainingWorker.train_mini_batch(data)``: the mini-batch/epoch loop now
  lives in the worker itself and already collects one metrics dict per
  optimizer step. Instead of monkey-patching ``update_policy`` we subclass
  ``TrainingWorker`` and hook ``train_batch`` (called once per optimizer
  step) to reduce and stash per-update metrics, then inject them into the
  final metrics dict as ``metrics["__update_metrics__"]`` in
  ``train_mini_batch``. This is strictly less invasive than the old monkey
  patch and survives upstream refactors of the loop body.
- ``MegatronPPOActor.forward_backward_batch`` -> ``engine.train_batch`` /
  ``BaseEngine.forward_backward_batch`` (loss computed via the registered
  ``ppo_loss`` loss fn; the ``vespo`` policy loss plugs in through
  ``get_policy_loss_fn`` exactly as before).
- ``actor_module`` / ``actor_optimizer`` / ``actor_optimizer_scheduler`` ->
  ``engine.module`` / ``engine.optimizer`` / ``engine.lr_scheduler``.
- Manual load/offload (``load_megatron_model_to_gpu`` etc.) and profiler
  handling -> ``engine.train_mode(...)`` / ``eval_mode(...)`` context
  managers and ``DistProfiler`` inside ``TrainingWorker``.
- ``get_megatron_last_lr`` + manual scheduler step -> ``engine.lr_scheduler_step()``
  (invoked by ``TrainingWorker.train_batch`` on the last mini-batch).
- Router replay set/clear around the update -> ``_with_routing_replay_flag``
  on ``ActorRolloutRefWorker.update_actor`` + handling inside
  ``MegatronEngine.forward_backward_batch``.
- ``mpu.is_pipeline_last_stage`` gating for metric collection ->
  ``engine.is_mp_src_rank_with_outputs()`` (per-mini-batch outputs are only
  produced on mp-src ranks; ``_postprocess_output`` already all-gathers
  metrics across the DP group, so every collect rank holds globally reduced
  values).
- Perf metrics (mfu, memory, lr): computed per mini-batch by
  ``TrainingWorker._postprocess_output``; no custom ``update_actor``
  override is needed anymore.

Custom ``policy_loss`` config handling is unchanged: unknown sub-keys of
``actor.policy_loss`` are stripped before ``omega_conf_to_dataclass`` and
restored afterwards (the ``vespo`` key is now a first-class
``PolicyLossConfig`` field, so it passes through dataclass conversion
directly; the strip/restore mechanism remains for any other custom keys).
"""

import logging
import os

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from tensordict import TensorDict

from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import tensordict_utils as tu
from verl.utils.metric import Metric
from verl.utils.profiler import DistProfiler
from verl.workers.config.actor import PolicyLossConfig
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

# Import to register custom policy loss functions (vespo, etc.)
# This import has side effects - it registers policy loss functions via decorators
import recipe.vespo.code.core_algos  # noqa: F401

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_PPO_LOGGING_LEVEL", "WARN"))

__all__ = ["ISReshapeMegatronActorRolloutRefWorker", "ISReshapeTrainingWorker"]

# Known fields in PolicyLossConfig dataclass - any other fields are custom loss configs
_POLICY_LOSS_KNOWN_FIELDS = frozenset(
    f.name for f in __import__("dataclasses").fields(PolicyLossConfig)
)

# Special key inside the actor metrics dict that carries the list of
# per-policy-update metric dicts back to the trainer. Keeping it inside the
# metrics dict (instead of a separate non-tensor field) mirrors the old VESPO
# trick: the metrics dict is a single pickled leaf, so no cross-worker
# consistency requirement applies to it.
UPDATE_METRICS_KEY = "__update_metrics__"


def _flatten_metric_values(val, out: list):
    if isinstance(val, list):
        for v in val:
            _flatten_metric_values(v, out)
    else:
        out.append(val)


def _reduce_update_metrics(metrics: dict) -> dict:
    """Reduce one mini-batch (= one optimizer step) metrics dict to scalars.

    Input format mirrors ``TrainingWorker._postprocess_output`` output:
    scalars (``loss``, ``grad_norm``, ``lr``, ``mfu``, ``perf/*``), ``Metric``
    objects or per-dp-rank lists of ``Metric`` (loss-fn metrics), and
    (nested) lists of plain numbers (per dp rank x micro batch).

    Reduction matches upstream semantics:
    - ``Metric`` -> ``Metric.aggregate_dp`` (mean over dp, then the metric's
      own aggregation over grad-accumulation values), exactly what
      ``train_mini_batch`` does per key.
    - plain numbers -> max/min/mean by key-name heuristic, same as
      ``verl.utils.metric.reduce_metrics``.
    """
    reduced = {}
    for key, val in metrics.items():
        if isinstance(val, Metric):
            reduced[key] = float(val.aggregate())
            continue
        if isinstance(val, list):
            flat: list = []
            _flatten_metric_values(val, flat)
            if not flat:
                continue
            if isinstance(flat[0], Metric):
                reduced[key] = float(Metric.aggregate_dp(flat))
                continue
            if not all(isinstance(x, (int, float, bool, np.integer, np.floating)) for x in flat):
                continue  # skip non-numeric values
            arr = np.asarray(flat, dtype=np.float64)
            if "max" in key:
                reduced[key] = float(arr.max())
            elif "min" in key:
                reduced[key] = float(arr.min())
            else:
                reduced[key] = float(arr.mean())
            continue
        if isinstance(val, torch.Tensor):
            if val.numel() == 1:
                reduced[key] = float(val.detach().item())
            continue
        if isinstance(val, (int, float, bool, np.integer, np.floating)):
            reduced[key] = float(val)
    return reduced


class ISReshapeTrainingWorker(TrainingWorker):
    """TrainingWorker that additionally reports per-optimizer-step metrics.

    ``train_mini_batch`` runs one ``train_batch`` call per optimizer step
    (mini-batch x epoch). We reduce each step's metrics to scalars and ship
    them to the trainer inside the final metrics dict under
    ``__update_metrics__`` so the trainer can log every policy update as a
    separate step (VESPO per-update logging).
    """

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def train_mini_batch(self, data: TensorDict) -> TensorDict:
        self._is_reshape_update_metrics: list[dict] = []
        try:
            output = super().train_mini_batch(data)
        finally:
            update_metrics = self._is_reshape_update_metrics
            self._is_reshape_update_metrics = []
        if output is not None and update_metrics:
            metrics = tu.get(output, "metrics")
            metrics[UPDATE_METRICS_KEY] = update_metrics
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    @DistProfiler.annotate(color="red", role="train_batch")
    def train_batch(self, data: TensorDict) -> TensorDict:
        output = super().train_batch(data)
        # Only mp-src ranks produce an output; each of them already holds
        # dp-globally-aggregated metrics (all-gather in _postprocess_output).
        update_metrics = getattr(self, "_is_reshape_update_metrics", None)
        if update_metrics is not None and output is not None:
            reduced = _reduce_update_metrics(tu.get(output, "metrics"))
            reduced["update_idx"] = len(update_metrics)
            update_metrics.append(reduced)
        return output


class ISReshapeMegatronActorRolloutRefWorker(ActorRolloutRefWorker):
    """
    Extended engine-stack ActorRolloutRefWorker for VESPO experiments.

    Core changes from parent:
    1. Uses ISReshapeTrainingWorker as the inner actor worker so that
       per-policy-update metrics are collected and shipped via
       ``metrics["__update_metrics__"]``.
    2. Handles custom policy_loss configs (strips unknown sub-keys before
       dataclass conversion in init_model, restores them afterwards).

    Note: Unlike the old stack, no ``update_actor`` override is needed:
    ``ActorRolloutRefWorker.update_actor`` -> ``ISReshapeTrainingWorker.train_mini_batch``
    already returns the metrics dict including ``__update_metrics__``, and
    offload/profiler/lr/mfu handling lives in ``TrainingWorker``.
    """

    actor_worker_cls = ISReshapeTrainingWorker

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """Initialize model; strip/restore custom policy_loss sub-keys."""
        # Step 1: Temporarily remove custom policy_loss configs to avoid dataclass conversion errors
        # This is needed because omega_conf_to_dataclass will fail on unknown fields
        custom_loss_configs = {}
        if self._is_actor and hasattr(self.config.actor, "policy_loss"):
            policy_loss = self.config.actor.policy_loss
            all_keys = list(policy_loss.keys()) if hasattr(policy_loss, "keys") else []
            custom_keys = [k for k in all_keys if k not in _POLICY_LOSS_KNOWN_FIELDS]

            if custom_keys:
                OmegaConf.set_struct(policy_loss, False)
                with open_dict(policy_loss):
                    for key in custom_keys:
                        custom_loss_configs[key] = policy_loss[key]
                        del policy_loss[key]

        # Step 2: Call parent's init_model (builds the inner ISReshapeTrainingWorker
        # via actor_worker_cls, plus rollout engine and checkpoint engine)
        super().init_model()

        # Step 3: Restore custom configs after parent init
        if custom_loss_configs:
            OmegaConf.set_struct(self.config.actor.policy_loss, False)
            with open_dict(self.config.actor.policy_loss):
                for key, value in custom_loss_configs.items():
                    self.config.actor.policy_loss[key] = value
            OmegaConf.set_struct(self.config.actor.policy_loss, True)

        # Step 4: Store custom configs on the worker for later inspection.
        # NOTE: the dataclass-converted actor config inside the engine's loss fn
        # only sees known PolicyLossConfig fields (e.g. `vespo`); any other
        # custom keys are only visible here on the omega config.
        if self._is_actor:
            self._custom_policy_loss_configs = custom_loss_configs
            if custom_loss_configs.get("use_nomu", False):
                raise NotImplementedError(
                    "[ISReshape] policy_loss.use_nomu (NoMu group-mean baseline) is not ported to the "
                    "engine-worker stack yet. The old implementation hooked MegatronPPOActor.update_policy, "
                    "which no longer exists; port it onto TrainingWorker.train_batch if needed."
                )
            logger.info(
                f"[ISReshape] Using ISReshapeTrainingWorker for per-update metrics, "
                f"custom_configs={custom_loss_configs}"
            )
