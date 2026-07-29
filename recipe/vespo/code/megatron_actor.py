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
VESPO Megatron Actor

This module is kept for backwards compatibility but the actual implementation
is in megatron_workers.py via the ISReshapeTrainingWorker hook.

Note: Per-update metrics collection is done by
ISReshapeTrainingWorker.train_batch/train_mini_batch in megatron_workers.py.

Upstream verl DELETED the legacy worker stack (verl/workers/actor/megatron_actor.py
with MegatronPPOActor), so this module only provides an import-safe stub:
importing it never fails, but instantiating ISReshapeMegatronPPOActor raises a
clear NotImplementedError pointing at the new worker class.
"""

# Import to register VESPO and related policy loss functions
import recipe.vespo.code.core_algos  # noqa: F401

__all__ = ["ISReshapeMegatronPPOActor"]

try:
    # Legacy stack, removed in latest upstream verl.
    from verl.workers.actor.megatron_actor import MegatronPPOActor as _MegatronPPOActor
except ImportError:
    _MegatronPPOActor = None


if _MegatronPPOActor is not None:

    class ISReshapeMegatronPPOActor(_MegatronPPOActor):
        """
        Extended MegatronPPOActor for VESPO experiments.

        Note: The actual per-update metrics implementation lives in
        megatron_workers.py (ISReshapeTrainingWorker) on the new engine stack.
        """

        pass

else:

    class ISReshapeMegatronPPOActor:  # noqa: D101
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(
                "ISReshapeMegatronPPOActor is unavailable: the legacy worker stack "
                "(verl.workers.actor.megatron_actor.MegatronPPOActor) was removed upstream. "
                "Use recipe.vespo.code.megatron_workers.ISReshapeMegatronActorRolloutRefWorker "
                "(engine-worker stack) instead."
            )
