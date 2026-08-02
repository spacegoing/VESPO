# origin_ops — running VESPO's ORIGINAL code on the fork-point-era verl image

Status: **ready to submit, not submitted.** Everything through step 3 of
`handoff_20260801_origimage/task.md` is done and verified; step 4 (the run) needs approval and
free nodes.

## What this answers

Every run in this project so far reproduces VESPO by *porting* it onto modern verl, and those
runs plateau on MATH-500 near 73–74 against a paper claim of 84.8. This one runs the
**original, unported** tree (`origin/main` @ `aa1f3045`, 2026-02-12) on the base image that
code was written against. If it plateaus too, that is a fact about the recipe/protocol; if it
does not, the port is implicated.

## Layout

```
origin_ops/
  Dockerfile.vespo-orig       base-image choice + the dependency audit, in comments
  confs/vespo_orig_n8_valn32.conf   the sco job
  ray_bootstrap_follow_v3.sh  origin copy; REPO defaults to origin_ops/tree
  submit.sh, sco_submit_pi.sh copies of the refract submitter (no refract paths inside)
  tools/ckpt_janitor.py       max_ckpt_to_keep is NOT honoured by this stack — run this
  compare_curves.py           merges resumed segments by experiment name
  tree/                       git worktree, branch orig/paper-protocol-0801
  logs_sco/, checkpoints/     outputs; OUTSIDE tree/, so ray never uploads them
```

Nothing here writes to `VESPO/`, `VESPO_refract/` (three live worktrees) or `vespo_dev/k8s/`.

## The invariant

```
$ git -C tree diff --stat aa1f3045 HEAD
 recipe/vespo/run/sync/vespo_orig_paper_N_8.sh | 363 ++++++++++++++++++++++++++
 1 file changed, 363 insertions(+)
```

One new launcher, **zero lines of algorithm code**. Its deltas from `vespo_N_8.sh` are exactly
the ones the migrated tree's `vespo_paper_N_8.sh` already carries — real paths, MATH-500 in the
val set, `val_kwargs.n=32`, `total_training_steps=188`, `save_freq` aligned to `test_freq=4`,
`EXP_SUFFIX` — so the only difference between this run and the reference curve is the code and
the image. Every one is justified in the file's header against the paper or a measurement.

**Corrected finding — the save-ordering "bug" does not exist on this stack.** The first draft of
this setup ran at `gpu_memory_utilization=0.60`, reasoning that the original tree validates
(`recipe/vespo/code/trainer.py:381`) before it saves (`:395`) and would therefore hit the
save-time OOM that cost the modern runs 210 failures. That reasoning was carried over from the
modern stack and is wrong here, on two independent counts:

1. **The engine is asleep at save time.** There is no `update_weights()` in this fit loop at all
   — weight sync happens inside the worker's sharding manager. Every generation, training *and*
   validation, goes through `AgentLoopManager.generate_sequences()`, which wakes the replicas on
   entry (`verl/experimental/agent_loop/agent_loop.py:938`) and **sleeps them again before
   returning** (`:951`). `replica.sleep()` reaches a real vLLM `sleep(level=1)` /
   `worker.sleep` (`vllm_async_server.py:565`), with `free_cache_engine` and `enable_sleep_mode`
   both defaulting True (`verl/workers/config/rollout.py:146,220`). `_validate()` uses that same
   path (`verl/trainer/ppo/ray_trainer.py:650`, async branch). So by the time `:395` saves, the
   pool is unmapped. The modern stack's OOM comes from `update_weights()` leaving vLLM awake
   (~117 GiB) *through* validation and the save — a window this stack does not have.
2. **It is not a fork regression here either.** This tree's *own* upstream
   `RayPPOTrainer.fit()` validates at `ray_trainer.py:1766` and saves at `:1788` — the same
   order the override uses. `method_diff.py` confirms the two `fit()` bodies differ only in the
   critic and multi-update calls, never in the validate/save sequence.

So no code fix is needed and **the run uses 0.80, the reference runs' value**, which keeps the
comparison clean. `GPU_MEM_UTIL=0.75` runs the original script's own value; `0.60` remains
available if a save ever does run short.

## Image

`registry.cn-sh-01.sensecore.cn/jd-ccr/verl:vespo-orig-0801` — pushed, docker v2s2 manifest
(`docker manifest inspect` confirms `application/vnd.docker.distribution.manifest.v2+json`,
so the containerd-OCI rejection does not apply).

Base **`verlai/verl:vllm012.latest`** (2025-12-29): the newest stable `latest` published before
the fork point `e1cd47b8` (2026-01-09), the tag `origin/main`'s own `docker/README.md` names,
and — decisively — the one that satisfies the tree's own pin `vllm>=0.8.5,<=0.12.0`
(`setup.py`). It ships vllm 0.12.0, exactly at the ceiling; `vllm015.dev` would violate it, so
"closest to VESPO's HEAD date" would have been the wrong rule.

Verified in-image, not assumed: Python 3.12.12, torch 2.9.0+cu129, CUDA 12.9, vllm 0.12.0,
megatron-core 0.15.0, mbridge 0.15.1, transformer_engine 2.10.0, flash_attn 2.8.1, ray 2.52.1,
numpy 1.26.4, plus deep_ep 1.0.0, apex, liger_kernel 0.6.4 (the run script sets
`moe_enable_deepep=True` and `use_fused_kernels=True`). verl is not installed in the base.

### Dependency delta — re-derived against the OLD base, not copied from the modern one

| dep | modern image | here | why |
|---|---|---|---|
| `math-verify` | added | **added** | `recipe/vespo/code/reward_function.py:43` hard-imports it and re-raises `ImportError`. It is the *only* failure when the whole recipe chain is imported in the bare base. |
| `nvidia-modelopt` (+`pulp`, `scipy<1.17`) | added | **not needed** | The modern tree reaches `verl/models/mcore/bridge.py` (NVIDIA megatron-bridge, which eagerly imports modelopt). Here the selector `vanilla_mbridge` defaults **True** (`verl/workers/config/engine.py:125`) and the run script does not override it, so the import goes to `verl/models/mcore/mbridge.py` → the `mbridge` pip package, already present at the 0.15.1 the code expects. megatron-bridge is not installed and never imported. |
| `cupy-cuda13x` (+`fastrlock`) | added | **not needed** | Required only by `verl/checkpoint_engine/nccl_checkpoint_engine.py`, which only the fully-async recipe enables. This is the sync recipe. It would also be the wrong wheel family — this base is CUDA 12.9, not 13. |

After the build: numpy 1.26.4, torch 2.9.0+cu129, vllm 0.12.0 all unchanged; math-verify 0.9.0
brought latex2sympy2_extended 1.11.0 + sympy 1.14.0 and nothing else.

## Pre-flight already done

* Recipe import chain in the bare base: everything imports clean except `reward_function`
  (math-verify) — that is how the dependency delta above was established rather than guessed.
* Same chain in the built image: all OK.
* **Hydra composes the real 96-argument driver command, rc=0**, with the run script driven by a
  fake `ray` on `PATH` so nothing was submitted. Resolved config confirms
  `total_training_steps=188`, `save_freq=4`, `test_freq=4`, `max_ckpt_to_keep=3`,
  `val_kwargs.n=32`, `gpu_memory_utilization=0.80`, `nnodes=8`, the 4-dataset val list including
  math500, and `default_local_dir` under `origin_ops/checkpoints`.
* `WANDB_API_KEY` injection verified: the original tree's `runtime_env.yaml` has no wandb key
  (the migrated tree's does). Rather than edit a tracked file, the launcher injects it into the
  temp runtime_env the script already builds, from the pod env (`sco --env`) — confirmed to land
  as `env_vars: WANDB_API_KEY: "…"` in the file handed to `ray job submit`.
* `submit.sh` dry-run resolves cleanly.

## Deliberate difference from the reference runs, besides code and image

`reward_model.launch_reward_fn_async=True` is **kept**. The port dropped it as a dead key
(commit `f121c43d`) because modern verl removed it. On this stack the key exists
(`verl/trainer/config/reward_model/reward_model.yaml:72`) but is read only by the `experimental/`
trainers, not by `ISReshapeTrainer` — so it is inert here too, and keeping it preserves the
original invocation.

## To run

```bash
cd /mnt/public_02/lichang93/jd_b200/vespo_dev/VESPO_origin
export PATH=/root/.sco/bin:$PATH
bash origin_ops/submit.sh origin_ops/confs/vespo_orig_n8_valn32.conf            # dry-run
bash origin_ops/submit.sh origin_ops/confs/vespo_orig_n8_valn32.conf --submit   # needs approval
```

Then, periodically — `max_ckpt_to_keep` is not honoured (measured: 10 checkpoints where 3 were
configured), and a 398 GiB checkpoint every 4 batches is ~18 TiB over the run:

```bash
python3 origin_ops/tools/ckpt_janitor.py --keep 3 \
  --root origin_ops/checkpoints/vespo_experiments      # --root holds one subdir PER RUN
```

## Compare

```bash
python3 origin_ops/compare_curves.py    # merges resumed segments by experiment name
```
Target: the stitched `_scratch` reference chain — 27 points, batch 33 → 836, avg 61.13,
MATH-500 73.66. Paper (avg@k): AIME25 44.3 | AIME24 59.6 | AMC23 91.4 | MATH-500 84.8.
The paper's metric is verl's `mean@k` (a bare key), **not** `best@k`.

## Cluster note

rldev was saturated at prep time (56 nodes, other agents holding 8-node jobs; several
SUSPENDED). Releasing nodes does not reserve them. Do not stop a running job to make room
without checking what is queued.
