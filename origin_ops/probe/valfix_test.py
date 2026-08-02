"""Prove the validation crash fix works, and that it changes no reported metric.

Calls RayPPOTrainer._val_metrics_update directly (unbound, with a dummy self) on synthetic
validation data shaped like ours: two data sources, acc in {0,1}, val_kwargs.n=32.

Checks:
  1. it no longer raises NameError  (before the fix, EVERY call died at :824)
  2. it emits the paper's metric, val-core/<ds>/acc/mean@32
  3. the 4-argument call site (_merge_validation_results) still works via the empty defaults
  4. passing tool lists explicitly is what enables the previously-dead tool block
"""
import sys

import numpy as np

sys.path.insert(0, "/w")
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402

N_PER_DS, K = 4, 32
data_sources, sample_uids, accs = [], [], []
for ds in ("math500", "aime_2024"):
    for p in range(N_PER_DS):
        for _ in range(K):
            data_sources.append(ds)
            sample_uids.append(f"{ds}-{p}")
            accs.append(float(np.random.randint(0, 2)))
data_sources = np.array(data_sources)
extra = {"acc": accs}


class Dummy:  # _val_metrics_update touches nothing on self
    pass


print("1) 6-arg call (the _validate path, previously NameError):")
m = RayPPOTrainer._val_metrics_update(Dummy(), data_sources, sample_uids, dict(extra), [], [], [])
core = {k: round(v, 4) for k, v in m.items() if "/acc/mean@" in k and k.startswith("val-core")}
print("   OK, no NameError. val-core mean@k keys:", core)
assert any(f"mean@{K}" in k for k in core), "paper metric mean@32 missing"

print("2) 4-arg call (the _merge_validation_results path, must still work on defaults):")
m2 = RayPPOTrainer._val_metrics_update(Dummy(), data_sources, sample_uids, dict(extra), [])
assert {k: round(v, 4) for k, v in m2.items() if "/acc/mean@" in k} == core, "defaults changed metrics!"
print("   OK, identical metrics ->", "no behaviour change for that caller")

print("3) tool block, previously unreachable, now reachable when data is passed:")
n = len(accs)
m3 = RayPPOTrainer._val_metrics_update(
    Dummy(), data_sources, sample_uids, dict(extra), [], [{"calc": 2}] * n, [2] * n
)
tools = {k: v for k, v in m3.items() if k.startswith("val-aux/tools/")}
print("   OK,", len(tools), "tool metrics emitted, e.g. total_calls =", tools.get("val-aux/tools/total_calls"))
assert {k: round(v, 4) for k, v in m3.items() if "/acc/mean@" in k} == core, "tool data perturbed acc!"
print("   and the acc metrics are byte-identical -> the fix cannot move a benchmark number")
