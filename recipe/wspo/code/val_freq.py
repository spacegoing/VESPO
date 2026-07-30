"""val-freq — per-problem success counts on a FIXED problem-id slot.

WHY THIS EXISTS
`val-core` reports `mean@4`, whose denominator is ROLLOUTS, not problems: a move of
0.058 on aime24 is 7 rollout flips out of 120, and the aggregate cannot say whether
that was 7 problems each losing one of four successes or 2 problems collapsing
entirely. This module records the per-problem counts so that distinction is
recoverable, and so exact pass@k, paired arm-vs-arm tests, and empirical noise can be
computed after the fact from the SAME generations val-core already paid for.

‼ val-core IS FROZEN. Nothing here feeds back into it. This module only READS the
lists val-core was given and writes to a separate `val-freq/` namespace plus disk.
In particular it never touches `reward_extra_infos_dict` with `[]` — that object is a
defaultdict, so a missing-key read would INSERT a key and silently add a new variable
to val-core's metric set.

‼ THE SLOT MUST BE STABLE. `uid` is a fresh uuid4 per val event
(`ray_trainer.py:624`), so it groups the n repeats within one event but is useless
across events or arms. `validation_shuffle` also defaults to True, so ARRIVAL ORDER is
not dataset order. The only stable key is `(data_source, index)`, where `index` comes
from the parquet's `extra_info.index` via `rl_dataset.py:418`. If that key is ever
degenerate this module REFUSES to emit rather than produce a scrambled array.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

# expected problem count per data_source; a mismatch means the slot map is wrong
EXPECTED_P = {"math-ai/amc23": 40, "math-ai/aime25": 30, "HuggingFaceH4/aime_2024": 30}


def _pass_at_k(c: int, n: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021): 1 - C(n-c, k)/C(n, k).

    NOT the logged `best@k`, which bootstraps k draws WITH REPLACEMENT from the same n
    responses and therefore scores a 1-of-4 problem as 0.684 instead of 1.0.
    """
    if k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def compute(data_sources, sample_indices, scores, step, out_dir=None, arm=None):
    """Returns a flat {metric_name: float} dict, and optionally writes the arrays.

    Never raises: validation observation must not be able to break a training run.
    On any refusal it returns a `val-freq/status` code so the silence is VISIBLE in
    wandb rather than looking like "the feature isn't on".
    """
    try:
        n = len(data_sources)
        if not (n == len(sample_indices) == len(scores)):
            return {"val-freq/status": -1.0}  # ragged inputs

        # (data_source, index) -> list of binary scores
        cell = defaultdict(list)
        for ds, idx, sc in zip(data_sources, sample_indices, scores):
            cell[(str(ds), int(idx))].append(float(sc))

        by_ds = defaultdict(dict)
        for (ds, idx), vals in cell.items():
            by_ds[ds][idx] = vals

        metrics: dict[str, float] = {}
        arrays: dict[str, dict] = {}

        for ds, idx2vals in by_ds.items():
            P = len(idx2vals)
            reps = {len(v) for v in idx2vals.values()}

            # ‼ NEGATIVE CONTROL. A degenerate slot map (e.g. extra_info.index absent,
            # so every row defaults to 0) would collapse P to 1 and produce a
            # confidently wrong array. Refuse, loudly, per data_source.
            expected = EXPECTED_P.get(ds)
            if P < 2 or (expected is not None and P != expected) or len(reps) != 1:
                metrics[f"val-freq/{ds}/status"] = -2.0
                metrics[f"val-freq/{ds}/n_slots_seen"] = float(P)
                continue

            n_rep = reps.pop()
            slots = sorted(idx2vals)
            counts = [int(round(sum(idx2vals[i]))) for i in slots]
            tot = sum(counts)

            arrays[ds] = {"index": slots, "successes": counts, "n_attempts": n_rep}

            metrics[f"val-freq/{ds}/status"] = 1.0
            metrics[f"val-freq/{ds}/n_problems"] = float(P)
            metrics[f"val-freq/{ds}/n_attempts"] = float(n_rep)
            # mean@n recomputed here purely as a CROSS-CHECK against val-core's own
            # number; it is never a substitute for it.
            metrics[f"val-freq/{ds}/mean_recomputed"] = tot / (P * n_rep)

            # exact, unbiased pass@k — replaces the degenerate bootstrap best@k
            k = 1
            while k <= n_rep:
                metrics[f"val-freq/{ds}/pass@{k}"] = sum(
                    _pass_at_k(c, n_rep, k) for c in counts
                ) / P
                k *= 2

            # The "bin fully aware" view. SIX FIXED fractional bins, not one key per
            # success count: at n=32 the per-count form emits 33 keys per dataset (99
            # across the trio) every val event, all of them exactly recoverable from the
            # per-problem array in the JSON shard. Fixed bins keep the metric store
            # scale-invariant and stay comparable across different n.
            _edges = [(0.0, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.0)]
            _names = ["p0", "p0_25", "p25_50", "p50_75", "p75_100", "p100"]
            fr = [c / n_rep for c in counts]
            for (lo, hi), nm in zip(_edges, _names):
                if lo == hi:
                    k = sum(1 for x in fr if x == lo)
                else:
                    k = sum(1 for x in fr if lo < x <= hi)
                metrics[f"val-freq/{ds}/frac_{nm}"] = k / P
            metrics[f"val-freq/{ds}/n_never_solved"] = float(counts.count(0))
            metrics[f"val-freq/{ds}/n_always_solved"] = float(counts.count(n_rep))

            # binomial SE of mean@n on THIS fixed problem set — the noise floor a
            # step-to-step or arm-vs-arm difference must clear to mean anything.
            var = sum((c / n_rep) * (1 - c / n_rep) / n_rep for c in counts) / (P * P)
            metrics[f"val-freq/{ds}/se_mean"] = math.sqrt(var)

        if out_dir and arrays:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"valfreq_step{int(step):07d}.json")
            payload = {"step": int(step), "arm": arm, "datasets": arrays}
            tmp = path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(payload, fh)
            os.replace(tmp, path)  # atomic: a reader never sees a half-written array

        return metrics
    except Exception as exc:  # observation must never break a run
        return {"val-freq/status": -3.0, "val-freq/err_len": float(len(str(exc)))}
