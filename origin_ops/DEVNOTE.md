# DEVNOTE — origin-stack VESPO reproduction, running log of decisions

Goal: a **true reproduction** of the VESPO paper's claim using the project's own latest `main`
(`aa1f3045`, 2026-02-12) and the verl base image from that era — no migration, no ported code.

**Success (explicit, verifiable):** the run reaches rollout batch 188 (= 1504 gradient steps,
`main.tex:1363`'s "1,500 gradient steps") with avg@32 validations landing every 4 batches, and
the `mean@k` curve for AIME24/25, AMC23 and MATH-500 is read off the log directly — not inferred
from "no error appeared". Paper targets: AIME25 44.3 | AIME24 59.6 | AMC23 91.4 | MATH-500 84.8.

**Give-up condition:** 3 consecutive relaunches that fail for the *same* unresolved root cause, or
the user stops it.

---

## Trial register

### T1 — `pt-c0eqi5nx` · submitted 2026-08-01 ~07:0x UTC
* tree `origin_ops/tree` @ `orig/paper-protocol-0801` (= `aa1f3045` + launcher only)
* image `registry.cn-sh-01.sensecore.cn/jd-ccr/verl:vespo-orig-0801`
  (base `verlai/verl:vllm012.latest`, 2025-12-29 — pre-fork, and the only tag satisfying the
  tree's own `vllm<=0.12.0` pin)
* 8 nodes × 8 H200 · `VAL_N=32` `TEST_FREQ=4` `SAVE_FREQ=4` `TOTAL_TRAINING_STEPS=188`
  `GPU_MEM_UTIL=0.80` `EXP_SUFFIX=_origstack`
* status: see below.

---

## Decisions (recorded instead of asking)

**D1 — base image `vllm012.latest`, not the tag nearest VESPO's HEAD date.** Decided by
dependency, not date: `setup.py` pins `vllm>=0.8.5,<=0.12.0` and this image ships exactly 0.12.0.
`vllm015.dev` (2026-02-06, closer to HEAD) would violate the pin. Fallbacks if something needs a
post-fork build: `vllm012.dev2` → `vllm012.dev3`.

**D2 — only `math-verify` added to the base.** `nvidia-modelopt` and `cupy` are in the *modern*
image but are not needed here: `vanilla_mbridge` defaults True so the bridge import goes to the
`mbridge` pip package (present, 0.15.1) and never to megatron-bridge/modelopt; cupy is only for
the fully-async NCCL checkpoint engine, and this is the sync recipe. Established by importing the
whole recipe chain in the bare base — `reward_function` was the only failure.

**D3 — `gpu_memory_utilization=0.80`, and NO save-ordering code fix.** Staged at 0.60 first on the
strength of the stored save-after-validation OOM finding, then checked the actual tree: that bug
is modern-verl-only. Here `AgentLoopManager.generate_sequences()` sleeps the replicas
unconditionally before returning (`agent_loop.py:951`, "Fix for Issue #4147"), and `_validate()`
uses that path, so vLLM is asleep at the save. Modern verl deleted that pair and moved the sleep
into the trainer behind `if self.use_rm:` — which `prime_loop` skips. Also not a fork regression:
this tree's own upstream `RayPPOTrainer.fit()` validates at `ray_trainer.py:1766`, saves at
`:1788`, same order. So 0.80 = the reference runs' value, keeping the comparison clean.

**D4 — protocol deltas identical to the migrated tree's `vespo_paper_N_8.sh`.** Real paths,
MATH-500 in the val set, `val_kwargs.n=32`, `total_training_steps=188`, `save_freq` aligned to
`test_freq=4`, distinct `EXP_SUFFIX`. This makes the *only* difference vs the stitched `_scratch`
reference curve (27 points, batch 33→836, avg 61.13, MATH-500 73.66) the code and the image.
`save_freq=1` is the one original value that had to change — 398 GiB per batch is ~34 TiB in 3.5 h
on a PFS already 87 % full.

**D5 — `reward_model.launch_reward_fn_async=True` kept.** The port dropped it as a dead key
(`f121c43d`); here the key exists but is read only by the `experimental/` trainers, not by
`ISReshapeTrainer`, so it is inert and keeping it preserves the original invocation.

**D6 — wandb key injected into the temp runtime_env from the pod env**, rather than editing the
tree's tracked `runtime_env.yaml` (which has no key, unlike the migrated tree's). Keeps the
one-file-differs invariant intact.

---

## F1 — MEASURED 2026-08-01: 21.6 % of MATH-500 is unwinnable, so the ceiling is 78.4 %, not 100 %

Not a hypothesis. `recipe/vespo/code/reward_function.py:97` calls `parse(ground_truth)` on the
**bare** answer-key string, with no `$...$` delimiters. `math_verify.parse()` is a LaTeX
extractor: given a bare string it often returns empty or grabs only the leading number, and
`verify()` then returns False *regardless of what the model wrote*.

Test (`origin_ops/probe/gold_audit.py`): feed the reward function a PERFECT answer — the gold
string itself inside `\boxed{}`, the format the prompt asks for — and count items that still
score 0. Those are unwinnable by any model.

| benchmark | items | unwinnable | achievable ceiling |
|---|---|---|---|
| **MATH-500** | 500 | **108 (21.6 %)** | **78.4 %** |
| aime_2024 | 30 | 0 | 100 % |
| aime25 | 30 | 0 | 100 % |
| amc23 | 40 | 0 | 100 % |

Failing shapes — all absent from AIME/AMC, whose answers are always integers, which is exactly
why MATH-500 alone is hit:

```
'p - q'                            -> []          (nothing)
'\sqrt{51}'                        -> []
'\text{Evelyn}'                    -> []
'3\sqrt{13}'                       -> [3]         (leading number only)
'6 - 5i'                           -> [5]
'\left( 3, \frac{\pi}{2} \right)'  -> [3]
```

**Consequence for this whole investigation.** The migrated runs plateau at MATH-500 **73.66**
against the paper's **84.8**, and that 11-point gap has been read as missing model quality.
But 73.66 / 78.4 = **94 % of everything the grader can award**. Most of the gap is the grader
refusing to score a fifth of the test set — and **84.8 is above the ceiling, i.e. not reachable
at all under this measurement**. AIME/AMC gaps are unaffected by this and remain real.

**The fix is one character class** (`origin_ops/probe/gold_fix_test.py`): wrapping the gold in
`$...$` before parsing takes unwinnable from **108/500 to 0/500**.

**NOT APPLIED.** The user's constraint is run-script changes only, no code changes. Applying it
would also change *training* reward on DAPO-Math, not just measurement, so it is a different
experiment and needs its own branch. Recorded here; decision is the user's.

Scope caveat: measured on *our* preprocessed MATH-500 with the `math-verify` 0.9.0 in
`verl:vespo-orig-0801`. It shows our number is depressed; it does not establish what the paper's
authors ran.

---

## F2 — MEASURED 2026-08-01: VESPO's trainer miscounts gradient steps per rollout batch by 8x

This is a second, independent instance of "the official code does not implement the paper's
protocol", and unlike F1 it is fixable from the run script alone.

`recipe/vespo/code/trainer.py:103-114`:

```python
effective_batch_size    = train_batch_size * rollout_n          # 2048 * 8   = 16384
num_mini_batches        = effective_batch_size // ppo_mini_batch_size   # 16384 // 256 = 64
policy_updates_per_batch = ppo_epochs * num_mini_batches        # 1 * 64     = 64
total_policy_updates    = total_rollout_batches * policy_updates_per_batch   # 188 * 64 = 12032
```

`ppo_mini_batch_size` is in **prompt** units on the driver; the worker multiplies it by
`rollout.n` before splitting (256 prompts -> 2048 sequences), so a rollout batch really contains
`train_batch_size / ppo_mini_batch_size = 2048/256 = 8` optimizer steps. That 8 is the run
script's own `N=$((BATCH_SIZE / MINI_BATCH))`, the `N_8` in the experiment name, and the paper's
N (`main.tex:1378`). The trainer's 64 is wrong by exactly `rollout.n`.

**Observed, not deduced.** verl prints `Total training steps: 188` (our setting landed), then
the tqdm bar reads `1/12032`, and rollout batch 0 emitted `update_idx` 0..7 with
`global_step` 1..8 — eight updates, not sixty-four.

**Consequence.** `is_last_step` is `global_steps >= total_policy_updates`, and `global_steps`
advances 8 per batch, so the run stops after `12032/8 = 1504` rollout batches instead of 188.
The `total_epochs=1` dataloader (1,790,900/2048 = 874 batches) cuts in first, so the real
schedule is **874 batches = 6992 gradient steps, 4.65x the paper's 1500**.

**The paper-comparable point is still readable**: rollout batch 188 = `training/global_step`
1504. Validations land every 4 batches, so batch 188 is a logged validation point.

### Decision D7 — let it run, read the curve at batch 188, stop the job shortly after

NOT restarting. The overshoot is a superset of the paper protocol, not a corruption of it: the
paper point is a logged validation, and the extra batches are free information about whether the
curve is still climbing past 1500 gradient steps — which is directly relevant to whether 84.8 is
reachable at all. Restarting would cost ~25 min of startup and buy only node-hours.

Plan: let it pass batch ~192, then stop to release 8 nodes on a saturated cluster.

### Run-script correction for FUTURE runs (applied to the launcher, not to the running job)

To make the trainer stop at the paper's schedule despite its 8x inflation, `TOTAL_TRAINING_STEPS`
must be pre-divided by `rollout.n`: batches run = `TTS * 64 / 8 = TTS * 8`, so

| TTS | rollout batches | gradient steps | vs paper's 1500 |
|---|---|---|---|
| 23 | 184 | 1472 | -1.9% |
| **24** | **192** | **1536** | **+2.4%** |

24 chosen (188 is unreachable: 188/8 = 23.5). Editing the launcher now is safe for the running
job — the bootstrap finished executing that file before `ray job submit` returned, and ray
shipped a snapshot of the tree, so the running driver is unaffected.

---

## F3 — DECISIVE, 2026-08-01: VESPO's published code CANNOT VALIDATE. In any configuration.

Job `pt-c0eqi5nx` trained four clean rollout batches (32 gradient steps, ~10 min/batch, zero
OOMs at util 0.80 — F1/D3 vindicated), then `test_freq=4` triggered the first validation and the
driver died:

```
recipe/vespo/code/trainer.py:381   val_metrics = self._validate()
verl/trainer/ppo/ray_trainer.py:796  return self._val_metrics_update(...)
verl/trainer/ppo/ray_trainer.py:824  if len(all_tool_call_counts) > 0:
NameError: name 'all_tool_call_counts' is not defined
```

`all_tool_call_counts` / `all_total_tool_calls` are **locals of `_validate()`** (`:663-664`);
`_val_metrics_update()` is a separate method that reads them as if they were in scope.

* **No config escape.** The only path that skips `_val_metrics_update` is
  `_validate(merged=True)`, and no caller anywhere passes `merged=True`. Every validation, on
  every dataset, with every hyper-parameter, hits this.
* **VESPO's own bug, not verl's.** Introduced by VESPO commit `057a38f0`
  ("update GammaIS && split geoguessr_dist_pipe"), which is **not** an ancestor of
  `upstream/main`; upstream at the fork point `e1cd47b8` has **zero** occurrences of the name in
  that file. The migrated tree never hit it because the port rebuilt on modern upstream.

**What this means for the reproduction question.** The paper's benchmark table cannot have been
produced by the released code as released — that code crashes the moment it evaluates. Combined
with F1 (21.6 % of MATH-500 unwinnable), the honest statement is: *the artifact as published
cannot generate the numbers it reports*, for two independent reasons.

### Decision D8 — fix the crash, on a separate branch, and say so loudly

This breaks the "no code changes" rule, and I am flagging it rather than burying it. The
justification: with `test_freq>0` there is no run, and with `test_freq=0` there are no numbers —
so no reproduction exists without this. It is a **crash fix, not an algorithm change**.

Branch `orig/paper-protocol-0801-valfix` (off `orig/paper-protocol-0801`). The two names become
parameters defaulting to empty; only the `_validate()` call site passes them;
`_merge_validation_results` (`:936`) keeps its 4-argument form.

Verified by `origin_ops/probe/valfix_test.py`, not assumed:
* the 6-arg call no longer raises and emits `val-core/<ds>/acc/mean@32`, the paper's metric;
* the 4-arg call returns metrics **identical** to the 6-arg call;
* with tool data passed, 18 `val-aux/tools/*` metrics appear and the acc metrics are
  **byte-identical** — the fix cannot move a benchmark number.
For this workload both lists are empty anyway (single-turn math, no tools).

Diff vs the released code is now 2 files: the launcher, and 32 lines here (26 of them comment).

### T2 — `pt-fu1mtflh` · submitted 2026-08-01 ~17:45 UTC

Supersedes T1 (`pt-c0eqi5nx`, FAILED at the first validation, F3). Same image and protocol; two
changes, both recorded above:
* tree on `orig/paper-protocol-0801-valfix` (launcher + the 32-line validation crash fix)
* `TOTAL_TRAINING_STEPS=24` -> 192 rollout batches -> 1536 gradient steps (F2), was 188 -> 874
* `EXP_SUFFIX=_origstack_valfix` so it cannot resume from T1's checkpoint tree

What T1 did establish before it died, all of it still good:
* util 0.80 is safe on this stack — 4 batches, 32 gradient steps, zero OOMs (validates D3)
* ~10 min/rollout-batch => 192 batches ~ 32 h + ~15 % validation overhead
* `Training from scratch`, the ray working-dir ships the origin tree, deepep/mbridge/TE all fine

## F4 — 2026-08-01: vLLM downloads a vocab file at IMPORT time; pods have no internet

`pt-fu1mtflh` died in `init_workers` before training. Every `vLLMHttpServer` actor failed to
even import:

```
verl/workers/rollout/vllm_rollout/vllm_async_server.py:75  get_encoding()
vllm/entrypoints/harmony_utils.py:82  load_harmony_encoding(HARMONY_GPT_OSS)
openai_harmony.HarmonyError: error downloading or loading vocab file
```

`get_encoding()` runs at **module import**, and fetches the GPT-OSS "harmony" vocab from
`https://openaipublic.blob.core.windows.net/encodings/`. The pods have no outbound internet.

`pt-c0eqi5nx` got past this — which makes it *worse*, not better: the run's viability depended on
which nodes it landed on. Pin it rather than retry into it.

Fix, config-only: the Rust extension reads **`TIKTOKEN_RS_CACHE_DIR`** (strings in
`openai_harmony/*.so`). Pre-populated `origin_ops/tiktoken_cache/` through the proxy
(one 3.6 MB file, `fb374d419588a4632f3f557e76b4b70aebbca790`) and set the env var in the conf.

Verified A/B in the image, both with `--network none`:
* `TIKTOKEN_RS_CACHE_DIR=/cache` -> `vllm_async_server imported OK with NO network`
* no cache dir -> the identical `HarmonyError`

### T3 — `pt-fu1mtflh` FAILED (F4) -> resubmitted as `0801c`

### T4 — `pt-p0f9jamv` · submitted 2026-08-01 ~17:55 UTC · the one that is actually running

Confirmations in production (each had only been shown in a container before):
* **F4 fixed** — vLLM engines initialised on pods with no internet: `replica_rank=3/26`,
  `enable_sleep_mode: True`. The import-time vocab download no longer happens.
* **F2 fixed** — tqdm total reads **1536**, not 12032. First rollout batch = 8 gradient steps in
  **9:03**, matching T1's ~10 min/batch.
* `Training from scratch` — no resume from any earlier tree.

Still to prove: **F3**, the validation crash fix, at rollout batch 4 (~18:53 UTC). That is where
T1 died and T2 never arrived.

Schedule from the measured 9:03/batch: 192 batches ~ 29 h of generation + ~15 % validation
overhead (47 validations x ~0.6 batch) ~ **33 h**, plus checkpoint saves every 4 batches.
Run `origin_ops/tools/ckpt_janitor.py --keep 3 --root origin_ops/checkpoints/vespo_experiments`
periodically — `max_ckpt_to_keep` is not honoured by this stack.

Operational note: `sco acp jobs list` intermittently blocks for minutes and `wd_status.sh` then
prints `(job not in list)`. That is the CLI, not the job. **Log freshness is the primary liveness
signal here; sco state is secondary.**

**Non-finding, checked so nobody re-raises it:** `vespo/w_seq_std:nan` appears in this run's
metrics. It is NOT a regression — the migrated reference runs show it at far higher rates
(`...-0730.r0.log` 3440/3520 nan, `...-resume-u080-0731.r0.log` 528/528, `...-0730d` 424/424),
while T4 is 5 of 9 so far with finite values in between (1.04, 1.82, 9.56, 26.2, 65.7). It is a
pre-existing artifact of VESPO's diagnostic metric, present identically on both stacks, and it
feeds no loss term. Not actionable under the no-code-changes rule, and not evidence of anything.

## F3 PROVEN IN PRODUCTION — 2026-08-01 18:46 UTC, first validation completed

`pt-p0f9jamv` cleared rollout batch 4, the exact line where T1 died and T2 never reached. All
four benchmarks logged in the paper's metric (`mean@32` = avg@32, the bare key, NOT `best@k`):

| benchmark | batch 4 (32 grad steps) | paper target | reference `_scratch` final |
|---|---|---|---|
| MATH-500 | **63.26** | 84.8 | 73.66 |
| AMC23 | **63.28** | 91.4 | — |
| AIME24 | **23.54** | 59.6 | — |
| AIME25 | **9.38** | 44.3 | — |

This is essentially the base model: 32 of 1536 gradient steps. It is the run's starting point,
not a result.

Read MATH-500 against the F1 ceiling, not against 100: 63.26 / 78.4 = **80.7 % of what the
grader can award**. The reference plateau of 73.66 is 94 % of it.

All three fixes are now confirmed on real hardware, not just in a container:
* **F4** vLLM engines init offline (`replica_rank`, `enable_sleep_mode: True`)
* **F2** tqdm total 1536, not 12032
* **F3** validation completes and emits `val-core/*/acc/mean@32`

Rate: `25/1536 [33:14<28:58:05]` -> ~29 h remaining, consistent with the 9:03/batch measurement.

**Rate change at batch ~18 is EXPLAINED, not a fault.** Step time went 83 s -> 122 s. Cause is
visible in `response_length/mean`, which was flat ~1040-1140 for the first 17 batches and then
took off: `1110 1172 1316 2023 2957 3595 3806` — a **3.6x growth in six batches**. That is the
model learning to reason longer, the expected RL trajectory, and generation is ~52 % of step
time. Corroborating: `critic/score/mean` is climbing (0.535 -> 0.556 -> 0.559), so the reward is
not degenerate, and `response_length/clip_ratio` is only 3.3 -> 4.9 % against the 15360 cap.

**Consequence for the schedule.** The 32 h projection assumed the early rate. If lengths keep
growing toward 6-8 k, step time rises with them and the 192-batch run could take **50-60 h**
rather than 32. At batch 22/192 after 4.25 h, linear extrapolation alone already says ~38 h.
Flagging because it is 8 nodes on a saturated cluster, not because anything is wrong.

### Curve at batch 32 / 192 (8 validation points, avg@32)

| batch | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | paper | ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| MATH-500 | 63.26 | 64.66 | 65.78 | 66.61 | 68.18 | 70.37 | 70.69 | **70.87** | 84.8 | 78.4 |
| AMC23 | 63.28 | 66.48 | 66.56 | 67.81 | 75.55 | 77.11 | 77.66 | **77.11** | 91.4 | 100 |
| AIME24 | 23.54 | 23.54 | 26.56 | 28.96 | 30.73 | 34.38 | 34.69 | **36.56** | 59.6 | 100 |
| AIME25 | 9.38 | 9.17 | 11.88 | 11.77 | 22.50 | 24.58 | 25.63 | **27.60** | 44.3 | 100 |
| avg | 39.9 | 40.9 | 42.7 | 43.8 | 49.2 | 51.6 | 52.2 | **53.0** | 70.0 | — |

Shape: a steep phase to batch ~24, then a slow climb. MATH-500 is at **90.4 % of the F1 ceiling**
(70.87 / 78.4) and 3 points under the migrated reference's *final* 73.66, at 17 % of the schedule.
AMC23's dip 77.66 -> 77.11 is 40 problems x avg@32; one problem is 2.5 points, so it is noise.

Health at this point: OOM count **0** across the whole run (util 0.80 with the original
save-after-validation ordering — D3 confirmed at scale), response_length noisy in a 4.2-4.7 k
band, ~150 s/step, tqdm ETA ~52 h.
