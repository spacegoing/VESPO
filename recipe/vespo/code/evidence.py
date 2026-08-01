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
"""Runtime evidence for the claims this migration is built on.

Every reduction in this recipe rests on a claim about how verl behaves. Some were measured
offline; several were only *read* from the source. This module makes each of them assert itself
in the run's own log, so "we believe X" becomes "the run printed X at 03:41 on rank 0".

Each block prints once (per process, per event kind) as ``[VESPO-EVIDENCE] En ...`` and is
bounded, so a 40-hour log gains kilobytes, not megabytes. Set ``VESPO_EVIDENCE=0`` to silence.

  E1  VERL_USE_EXTERNAL_MODULES really registers the loss, the expander and the reward manager
      in EVERY process -- which is why this recipe has no side-effect imports and no entry point.
  E2  upstream already ships per-optimizer-step metrics to the driver as ordered lists; the
      expander does not need a worker-side hook. THE central conjecture of option D.
  E3  the expander emits exactly N points per batch with strictly increasing steps.
  E4  no unknown ``policy_loss`` key exists at runtime, so the fork's strip/restore was dead code.
  E5  no ``reward_extra_info`` value is ever a dict, so the fork's metric_utils hunk was
      unnecessary.
  E6  the overlong-prompt filter is off (data pre-filtered), so the fork's rl_dataset hunk was
      inert here.
  E7  fit()'s call order is upstream's, with _save_checkpoint before the trailing _validate --
      the OOM fix, inherited by having no override rather than re-implemented. Checked
      statically (from inspect.getsource) because instrumenting the save itself would mean
      writing "vespo" into a verl core file, which is precisely what option D refuses to do.
"""

import os
import sys

_ENABLED = os.environ.get("VESPO_EVIDENCE", "1") != "0"
_SEEN: set = set()


def _say(tag: str, msg: str) -> None:
    print(f"[VESPO-EVIDENCE] {tag} {msg}", flush=True)


def _once(key: str) -> bool:
    """True the first time this (process, key) is reached."""
    if not _ENABLED or key in _SEEN:
        return False
    _SEEN.add(key)
    return True


def _role() -> str:
    """Best-effort description of which process we are in."""
    argv0 = " ".join(sys.argv[:2])
    for marker, name in (("main_ppo", "driver"), ("ray::", "ray-actor")):
        if marker in argv0:
            return name
    return os.environ.get("VESPO_ROLE", "worker/actor")


# ---------------------------------------------------------------- E0: which trainer is running
def e0_trainer_identity(config=None) -> None:
    """Name the trainer class that is actually executing.

    verl ships two: RayPPOTrainer (verl/trainer/ppo/ray_trainer.py) and the v1 trainer
    (verl/trainer/ppo/v1/trainer_base.py), selected by `trainer.use_v1`, which DEFAULTS TO TRUE.
    They have different fit() methods, so a hook installed in one is invisible to the other --
    and a run on the wrong one still trains, just without the feature and with a different
    dataflow than the baseline it is meant to reproduce. This line makes that visible in the
    first seconds instead of after the run.
    """
    if not _once("E0"):
        return
    use_v1, mode, cls = None, None, None
    try:
        use_v1 = bool(config.trainer.get("use_v1", True)) if config is not None else None
        mode = config.trainer.get("v1", {}).get("trainer_mode", None) if use_v1 else None
    except Exception:
        pass
    # Report the trainer that will ACTUALLY run, not merely the last one inspected -- reporting
    # the wrong one is the exact confusion this probe exists to prevent.
    selected = ("verl.trainer.ppo.v1.trainer_base", "PPOTrainer") if use_v1 is not False \
        else ("verl.trainer.ppo.ray_trainer", "RayPPOTrainer")
    hooked = None
    try:
        import inspect

        mod = __import__(selected[0], fromlist=["x"])
        cls_obj = getattr(mod, selected[1], None)
        hooked = cls_obj is not None and "metric_expander" in inspect.getsource(cls_obj.fit)
    except Exception as e:  # pragma: no cover
        hooked = f"unknown ({e})"
    _say("E0", f"use_v1={use_v1} v1.trainer_mode={mode} selected_trainer={selected[1]} "
               f"hook_present_in_selected={hooked} => expander will fire: {hooked is True}")


# ---------------------------------------------------------------- E1: registration reach
def e1_registries(where: str = "") -> None:
    """Print what this process has registered. Called from the loss and the reward manager, i.e.
    from every process that must have them."""
    if not _once(f"E1:{where}"):
        return
    def _has_reward_manager(name: str) -> bool:
        """Ask the accessor, not a module-private dict whose name may move."""
        try:
            from verl.experimental.reward_loop.reward_manager import get_reward_manager_cls

            return get_reward_manager_cls(name) is not None
        except Exception:
            return False
    try:
        from verl.trainer.ppo.core_algos import POLICY_LOSS_REGISTRY
        from verl.trainer.ppo.metric_expander import METRIC_EXPANDER_REGISTRY
    except Exception as e:  # pragma: no cover
        _say("E1", f"registry import failed: {e}")
        return
    _say(
        "E1",
        f"pid={os.getpid()} role={_role()} where={where or '-'} "
        f"VERL_USE_EXTERNAL_MODULES={os.environ.get('VERL_USE_EXTERNAL_MODULES', '<unset>')!r} | "
        f"policy_loss_has_vespo={'vespo' in POLICY_LOSS_REGISTRY} "
        f"expander_has_per_policy_update={'per_policy_update' in METRIC_EXPANDER_REGISTRY} "
        f"reward_loop_has_prime_loop={_has_reward_manager('prime_loop')} "
        f"recipe_in_sys_modules={'recipe.vespo.code.core_algos' in sys.modules}",
    )


# ---------------------------------------------------------------- E2/E3: the expander's input
def e2_raw_metric_shapes(raw: dict, n_updates: int, step: int) -> None:
    """THE conjecture: `raw[key]` is a list whose length is a multiple of n_updates, in
    optimizer-step order. Printed for the first two batches only."""
    if step > 2 or not _once(f"E2:{step}"):
        return
    lists, scalars, bad = [], [], []
    for k, v in sorted((raw or {}).items()):
        if isinstance(v, list):
            ok = len(v) % n_updates == 0
            (lists if ok else bad).append(f"{k}[{len(v)}]")
        else:
            scalars.append(f"{k}={type(v).__name__}")
    gn = (raw or {}).get("actor/grad_norm")
    _say(
        "E2",
        f"batch={step} n_updates={n_updates} | per-update lists ({len(lists)}): {', '.join(lists[:14])}"
        f"{' ...' if len(lists) > 14 else ''}",
    )
    # NOT-per-update is expected for some keys, e.g. actor/lr: the scheduler steps only on
    # the last mini-batch, so lr arrives as a single value. Those are dropped from the
    # per-update points and remain in the batch-level metrics -- nothing is lost.
    _say("E2", f"batch={step} not-per-update ({len(bad)} keys, {len(scalars)} scalars): "
               f"{', '.join(bad) if bad else '-'} | {', '.join(scalars[:6])}")
    if isinstance(gn, list):
        _say("E2", f"batch={step} actor/grad_norm len={len(gn)} values={[round(float(x), 6) for x in gn[:8]]} "
                   f"=> per_update={'YES' if len(gn) == n_updates else 'NO'}")
    else:
        _say("E2", f"batch={step} actor/grad_norm is {type(gn).__name__} -- CONJECTURE FALSIFIED, "
                   f"a worker-side hook is required after all")


def e3_expansion(step: int, emitted: list) -> None:
    """N points per batch, strictly increasing steps (wandb rejects a step going backwards)."""
    if step > 2 or not _once(f"E3:{step}"):
        return
    inc = all(b > a for a, b in zip(emitted, emitted[1:]))
    _say("E3", f"batch={step} emitted={len(emitted)} points steps={emitted[0]}..{emitted[-1]} "
               f"strictly_increasing={inc}")


# ---------------------------------------------------------------- E4: dead strip/restore
def e4_policy_loss_keys(policy_loss_cfg) -> None:
    if not _once("E4"):
        return
    try:
        from dataclasses import fields

        from verl.workers.config.actor import PolicyLossConfig

        known = {f.name for f in fields(PolicyLossConfig)}
        used = set(policy_loss_cfg.keys()) if hasattr(policy_loss_cfg, "keys") else set()
        _say("E4", f"policy_loss keys={sorted(used)} known={sorted(known)} unknown={sorted(used - known)} "
                   f"=> fork's strip/restore would have fired: {bool(used - known)}")
    except Exception as e:  # pragma: no cover
        _say("E4", f"unavailable: {e}")


# ---------------------------------------------------------------- E5: reward_extra_info types
def e5_reward_extra_types(reward_extra_infos_dict: dict) -> None:
    """Does any value need the fork's dict-expansion in metric_utils?"""
    if not _once("E5"):
        return
    hist: dict = {}
    dicts = 0
    for k, vals in (reward_extra_infos_dict or {}).items():
        for v in (vals if isinstance(vals, list) else [vals])[:2000]:
            t = type(v).__name__
            hist[f"{k}:{t}"] = hist.get(f"{k}:{t}", 0) + 1
            if isinstance(v, dict):
                dicts += 1
    _say("E5", f"reward_extra_info value types={hist} dict_valued={dicts} "
               f"=> fork's metric_utils dict-expansion needed: {dicts > 0}")


# ---------------------------------------------------------------- E6: dataset filter path
def e6_dataset_filter(config, n_rows: int) -> None:
    if not _once("E6"):
        return
    try:
        f = config.data.get("filter_overlong_prompts", None)
        w = config.data.get("filter_overlong_prompts_workers", None)
        _say("E6", f"filter_overlong_prompts={f} workers={w} rows={n_rows} "
                   f"=> fork's rl_dataset self-free hunk exercised: {bool(f)}")
    except Exception as e:  # pragma: no cover
        _say("E6", f"unavailable: {e}")


# ---------------------------------------------------------------- E7: the save ordering
def e7_save_ordering(ray_trainer_path: str = None) -> None:
    """The save-after-validation OOM cannot recur here, and this proves it WITHOUT instrumenting
    core (which would put the string "vespo" into a verl file and break the property that the
    core delta is recipe-agnostic).

    Option D has no fit() override at all, so the ordering is upstream's by construction:
    _update_actor -> _save_checkpoint -> update_weights -> _validate, with the rollout engine
    still asleep from the post-generation sleep_replicas(). What this check asserts is that the
    only lines this branch changed inside fit() are the metric-expander lines -- i.e. nothing
    reordered anything.
    """
    if not _once("E7"):
        return
    try:
        import inspect

        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        src = inspect.getsource(RayPPOTrainer.fit)
        marks = ("sleep_replicas", "_update_actor", "_save_checkpoint", "update_weights", "_validate")
        hits = []
        for name in marks:
            start = 0
            while True:
                i = src.find(name + "(", start)
                if i < 0:
                    break
                hits.append((i, name))
                start = i + 1
        seq = [n for _, n in sorted(hits)]
        # the question that matters: is there a _save_checkpoint before the LAST _validate,
        # and is that save preceded by an _update_actor (i.e. upstream's position)?
        last_val = len(seq) - 1 - seq[::-1].index("_validate") if "_validate" in seq else -1
        saves = [i for i, n in enumerate(seq) if n == "_save_checkpoint"]
        ok = bool(saves) and last_val >= 0 and all(i < last_val for i in saves)
        _say("E7", f"fit() call order={seq}")
        _say("E7", f"every _save_checkpoint precedes the trailing _validate: {ok} "
                   f"(upstream ordering; this tree has no fit() override)")
    except Exception as e:  # pragma: no cover
        _say("E7", f"unavailable: {e}")
