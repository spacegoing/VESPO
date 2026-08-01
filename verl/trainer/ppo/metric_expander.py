# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Pluggable expansion of one training step's metrics into several logged points.

``RayPPOTrainer.fit`` logs exactly one point per rollout batch. A recipe that studies what
happens *inside* a batch -- the mini-batch optimizer steps, of which there are
``train_batch_size / ppo_mini_batch_size`` -- needs a finer x-axis than that. The per-step values
already exist: ``TrainingWorker.train_mini_batch`` merges each optimizer step's metrics with
``append_to_dict``, so scalar metrics arrive at the driver as ordered lists. They are lost only
because ``reduce_metrics`` means them immediately afterwards.

Rather than have such recipes copy the whole ``fit`` loop -- which silently drifts from upstream
and hides regressions inside a method no file-level diff can pair with its original -- this module
provides the same registry-plus-decorator extension point used for policy losses
(``verl.trainer.ppo.core_algos.register_policy_loss``).

An expander is a callable

    expander(metrics, raw_actor_metrics, *, config, step) -> Iterable[tuple[int, dict]]

returning ``(step, data)`` pairs to log, in strictly increasing ``step`` order (trackers such as
wandb reject a step that moves backwards). ``metrics`` is the fully assembled batch-level dict
that ``fit`` would otherwise have logged once; ``raw_actor_metrics`` is a copy of the actor's
metrics dict taken *before* ``reduce_metrics`` collapsed it, i.e. the per-optimizer-step lists.

With ``trainer.metric_expander: null`` (the default) none of this is reachable and ``fit`` logs
exactly as it always has.

Usage:

    from verl.trainer.ppo.metric_expander import register_metric_expander

    @register_metric_expander("per_policy_update")
    def _expand(metrics, raw, *, config, step):
        ...
        yield step, metrics
"""

from collections.abc import Callable, Iterable
from typing import Any, Optional

__all__ = ["METRIC_EXPANDER_REGISTRY", "register_metric_expander", "get_metric_expander"]

MetricExpanderFn = Callable[..., Iterable[tuple[int, dict[str, Any]]]]

METRIC_EXPANDER_REGISTRY: dict[str, MetricExpanderFn] = {}


def register_metric_expander(name: str) -> Callable[[MetricExpanderFn], MetricExpanderFn]:
    """Register a metric expander under ``name`` for use via ``trainer.metric_expander``."""

    def decorator(func: MetricExpanderFn) -> MetricExpanderFn:
        if name in METRIC_EXPANDER_REGISTRY and METRIC_EXPANDER_REGISTRY[name] != func:
            raise ValueError(f"Metric expander {name} has already been registered: {METRIC_EXPANDER_REGISTRY[name]}")
        METRIC_EXPANDER_REGISTRY[name] = func
        return func

    return decorator


def get_metric_expander(name: Optional[str]) -> Optional[MetricExpanderFn]:
    """Return the expander registered under ``name``; ``None`` keeps upstream logging behaviour."""
    if not name:
        return None
    if name not in METRIC_EXPANDER_REGISTRY:
        raise ValueError(
            f"Unsupported metric expander: {name}. Registered: {list(METRIC_EXPANDER_REGISTRY.keys())}. "
            "A recipe must be imported before the trainer runs -- see VERL_USE_EXTERNAL_MODULES."
        )
    return METRIC_EXPANDER_REGISTRY[name]
