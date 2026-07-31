#!/usr/bin/env python3
"""WSPO smoke suite. Every check is written so it CAN fail — each prints the
measured value beside the expected one, not just PASS."""
import os, sys, math
os.environ.setdefault("WSPO_DELTA_POS", "7.013716e-03")
os.environ.setdefault("WSPO_DELTA_NEG", "6.491180e-03")
os.environ.setdefault("WSPO_GAMMA", "0.80")
os.environ.setdefault("WSPO_QFLOOR", "1")

import numpy as np, torch
FAIL = []
def chk(name, cond, got="", want=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   got={got} want={want}" if got != "" else ""))
    if not cond: FAIL.append(name)

print("1. import + registration")
import recipe.wspo.code.core_algos as W
from verl.trainer.ppo.core_algos import get_policy_loss_fn, get_adv_estimator_fn
chk("policy loss 'wspo' registered", get_policy_loss_fn("wspo") is not None)
chk("adv estimator 'wspo' registered", get_adv_estimator_fn("wspo") is not None)

print("2. advantage + band numerics (2 groups x 4 rollouts, binary reward {0,1})")
# g0: 1 success of 4 -> p=0.25 ; g1: 3 of 4 -> p=0.75
R = torch.tensor([1., 0., 0., 0.,  1., 1., 1., 0.])
L = 5
tlr = torch.zeros(8, L); tlr[:, -1] = R
mask = torch.ones(8, L)
idx = np.array(["g0"]*4 + ["g1"]*4)
adv, ret = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
a = adv[:, 0]
# Rbar_g = .25 / .75 ; Rbar_dom = .5 ; R_maxres(dom) = max|R-.5| = .5
want_a = torch.tensor([.75, -.25, -.25, -.25,  .25, .25, .25, -.75]) / 0.5
chk("A_tau = (R-Rbar_g)/R_maxres(dom)", torch.allclose(a, want_a, atol=1e-5),
    got=[round(float(x), 4) for x in a[:4]], want=[round(float(x), 4) for x in want_a[:4]])
d = W.last_diagnostics()
chk("p_g read from ACCURACY (mean 0.5)", abs(d["wspo/p_g_mean"] - 0.5) < 1e-6,
    got=round(d["wspo/p_g_mean"], 6), want=0.5)
# q-floor: g0 p=.25 -> q=.5 -> d~(g)=1 ; g1 p=.75 -> d~(g)=4*.75*.25=.75
chk("d~(g) q-floored mean = (1+0.75)/2", abs(d["wspo/d_tilde_g_mean"] - 0.875) < 1e-6,
    got=round(d["wspo/d_tilde_g_mean"], 6), want=0.875)
# first observation: d~(dom) == d_hat(dom) = 4*.5*.5 = 1
chk("d~(dom) at a=1 equals d_hat(dom)=1", abs(d["wspo/d_tilde_dom"] - 1.0) < 1e-6,
    got=round(d["wspo/d_tilde_dom"], 6), want=1.0)
ep, en = W.pop_last_bands()
chk("eps+ = d~(dom)*d~(g)*delta+  (g0 row)", abs(float(ep[0]) - 1.0*1.0*7.013716e-3) < 1e-9,
    got=f"{float(ep[0]):.6e}", want=f"{7.013716e-3:.6e}")
chk("eps+/eps- ratio preserved = 1.080499", abs(float(ep[0]/en[0]) - 1.080499) < 1e-5,
    got=round(float(ep[0]/en[0]), 6), want=1.080499)

print("3. q-floor OFF (nWSPO-H) differs from ON")
os.environ["WSPO_QFLOOR"] = "0"
W._H_STATE = None
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
d0 = W.last_diagnostics(); W.pop_last_bands()
# no floor: g0 -> 4*.25*.75=.75 ; g1 -> .75  => mean .75
chk("d~(g) unfloored mean = 0.75", abs(d0["wspo/d_tilde_g_mean"] - 0.75) < 1e-6,
    got=round(d0["wspo/d_tilde_g_mean"], 6), want=0.75)
chk("floor CHANGES the band (negative control)", abs(d0["wspo/d_tilde_g_mean"] - d["wspo/d_tilde_g_mean"]) > 1e-3)
os.environ["WSPO_QFLOOR"] = "1"

print("4. EMA warm-up ramp")
W._H_STATE = None
seq = []
for _ in range(4):
    W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
    seq.append(W.last_diagnostics()["wspo/d_tilde_dom"]); W.pop_last_bands()
chk("d~ stays at 1.0 on a constant signal", all(abs(x - 1.0) < 1e-9 for x in seq), got=[round(x,6) for x in seq])
chk("acount advanced to 4", W._H_STATE.acount[0] == 4, got=W._H_STATE.acount[0], want=4)

print("5. whole-group assertion fires on a fragment (negative control)")
try:
    W._H_STATE = None
    W.compute_wspo_advantage(token_level_rewards=tlr[:5], response_mask=mask[:5],
                             index=np.array(["g0"]*4 + ["g1"]))
    chk("fragmentary batch REJECTED", False, got="no assert")
except AssertionError:
    chk("fragmentary batch REJECTED", True)

print("6. loss: clip binds by ADVANTAGE sign, s_tau is the token mean")
W._H_STATE = None
adv, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
ep, en = W.pop_last_bands()
class Cfg:
    policy_loss = {"loss_mode": "wspo"}
    loss_agg_mode = "seq-mean-token-mean"
    global_batch_info = {}
cfg = Cfg()
W.set_worker_bands(ep, en)
old = torch.zeros(8, L)
new = torch.full((8, L), math.log(1.5))          # ratio 1.5 -> s_tau = 1.5, way outside eps
loss, m = W.compute_policy_loss_wspo(old_log_prob=old, log_prob=new, advantages=adv,
                                     response_mask=mask.bool(), loss_agg_mode="seq-mean-token-mean",
                                     config=cfg)
chk("s_tau = token-mean ratio = 1.5", abs(m["wspo/s_tau_mean"] - 1.5) < 1e-4,
    got=round(m["wspo/s_tau_mean"], 6), want=1.5)
chk("clip binds everywhere at ratio 1.5", abs(m["wspo/cf_all"] - 1.0) < 1e-9,
    got=m["wspo/cf_all"], want=1.0)
chk("loss is finite", torch.isfinite(loss).all(), got=float(loss))
# ‼ SECOND CALL, same step: the escaped bug was a once-only write that raised on
# micro-batch 2. Every subsequent micro-batch must re-arm the handoff and succeed.
W.set_worker_bands(ep, en)
loss2, m2 = W.compute_policy_loss_wspo(old_log_prob=old, log_prob=new, advantages=adv,
                                       response_mask=mask.bool(), loss_agg_mode="seq-mean-token-mean",
                                       config=cfg)
chk("SECOND micro-batch succeeds (regression: frozen-attr bug)", abs(float(loss2)-float(loss)) < 1e-12,
    got=float(loss2), want=float(loss))
try:
    W.compute_policy_loss_wspo(old_log_prob=old, log_prob=new, advantages=adv,
                               response_mask=mask.bool(), loss_agg_mode="seq-mean-token-mean", config=cfg)
    chk("stale band is REFUSED, not silently reused", False, got="no assert")
except AssertionError:
    chk("stale band is REFUSED, not silently reused", True)

W.set_worker_bands(ep, en)
new0 = torch.zeros(8, L)                          # ratio 1.0 -> no clip
loss0, m0 = W.compute_policy_loss_wspo(old_log_prob=old, log_prob=new0, advantages=adv,
                                       response_mask=mask.bool(), loss_agg_mode="seq-mean-token-mean",
                                       config=cfg)
chk("clip does NOT bind at ratio 1.0 (negative control)", abs(m0["wspo/cf_all"]) < 1e-9,
    got=m0["wspo/cf_all"], want=0.0)
chk("delta_eff = 0 at ratio 1.0", abs(m0["wspo/delta_eff_mean"]) < 1e-9, got=m0["wspo/delta_eff_mean"])

print("7. per-iteration DUMP (the instrument that was dead wiring until 2026-07-29)")
import tempfile, glob
dd = tempfile.mkdtemp(prefix="wspo_dump_")
os.environ["BSPO_STATS_ENABLE"] = "1"
os.environ["BSPO_STATS_DUMP_DIR"] = dd
W._H_STATE = None
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
W.pop_last_bands()
files = sorted(glob.glob(os.path.join(dd, "*.npz")))
chk("dump WRITES a shard", len(files) == 1, got=[os.path.basename(f) for f in files], want=["iter_000001.npz"])
if files:
    z = np.load(files[0])
    # the axis label must be the TRAINING-ITERATION index, not a mini-batch counter
    chk("shard is acount-indexed (iter_000001 at acount=1)",
        os.path.basename(files[0]) == "iter_000001.npz" and int(z["acount"]) == 1,
        got=f"{os.path.basename(files[0])} acount={int(z['acount'])}", want="iter_000001.npz acount=1")
    need = {"p_g", "q_g", "dtil_g", "n_g", "uid", "dom", "R", "adv_tau", "c_tau",
            "eps_pos", "eps_neg", "seq_len", "dhat_dom", "dtil_dom", "R_maxres",
            "delta_pos", "delta_neg", "gamma_star", "qfloor"}
    chk("shard carries every key item-9 needs", need.issubset(set(z.files)),
        got=sorted(need - set(z.files)) or "none missing", want="none missing")
    # the values must be the REAL ones, not zeros/placeholders
    chk("dumped p_g == the true group accuracies", np.allclose(np.sort(z["p_g"]), [0.25, 0.75]),
        got=sorted(np.round(z["p_g"], 4).tolist()), want=[0.25, 0.75])
    chk("dumped n_g == 4 per group (item-9's n)", np.all(z["n_g"] == 4), got=z["n_g"].tolist(), want=[4, 4])
    chk("dumped q_g is FLOORED (0.25 -> 0.5)", np.allclose(np.sort(z["q_g"]), [0.5, 0.75]),
        got=sorted(np.round(z["q_g"], 4).tolist()), want=[0.5, 0.75])
    chk("dumped delta frame matches the env", abs(float(z["delta_pos"]) - 7.013716e-03) < 1e-12,
        got=float(z["delta_pos"]), want=7.013716e-03)
# a second iteration must produce a SECOND shard, not overwrite the first
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
W.pop_last_bands()
chk("second iteration writes a SECOND shard", len(glob.glob(os.path.join(dd, "*.npz"))) == 2,
    got=len(glob.glob(os.path.join(dd, "*.npz"))), want=2)

print("8. NEGATIVE CONTROL: a dump failure must NOT kill training")
os.environ["BSPO_STATS_DUMP_DIR"] = "/proc/cannot/write/here"
W._DUMP_WARNED = False
W._H_STATE = None
try:
    a8, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
    W.pop_last_bands()
    chk("training SURVIVES an unwritable dump dir", torch.isfinite(a8).all())
    chk("advantage is still correct when the dump fails",
        torch.allclose(a8[:, 0], want_a, atol=1e-5), got=[round(float(x), 4) for x in a8[:4, 0]])
    chk("the failure was REPORTED, not swallowed", W._DUMP_WARNED is True, got=W._DUMP_WARNED, want=True)
except Exception as e:
    chk("training SURVIVES an unwritable dump dir", False, got=f"{type(e).__name__}: {e}")
# and with the dump switched off, nothing is written at all
os.environ["BSPO_STATS_ENABLE"] = "0"
dd2 = tempfile.mkdtemp(prefix="wspo_nodump_")
os.environ["BSPO_STATS_DUMP_DIR"] = dd2
W._H_STATE = None
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
W.pop_last_bands()
chk("ENABLE=0 writes NOTHING (so the 5 non-dump arms are untouched)",
    len(glob.glob(os.path.join(dd2, "*.npz"))) == 0, got=len(glob.glob(os.path.join(dd2, "*.npz"))), want=0)

print("13. ‼ diagnostics survive the driver->worker crossing ON A TENSOR (no shared-file hook)")
os.environ["WSPO_TRAIN_BATCH_SIZE"]="2048"; os.environ["WSPO_MINI_BATCH"]="256"
W._H_STATE = None
advT, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
epT, enT = W.pop_last_bands()
driver_diag = W.last_diagnostics()
vec = W.diag_vector(device=epT.device, dtype=epT.dtype, B=epT.shape[0])
chk("vector shape is [B, K]", tuple(vec.shape) == (8, len(W._DIAG_KEYS)),
    got=tuple(vec.shape), want=(8, len(W._DIAG_KEYS)))
chk("every row identical (any micro-batch slice is valid)", bool((vec[0] == vec[-1]).all()))
# simulate the worker: EMPTY module state, decode from a CHUNKED slice
W._LAST_DIAG = {}
sliced = vec[2:5]                      # what a micro-batch would receive
dec = W.decode_diag(sliced)
chk("decoded on a worker with an EMPTY _LAST_DIAG", len(dec) == len(W._DIAG_KEYS),
    got=len(dec), want=len(W._DIAG_KEYS))
for k in ("wspo/d_tilde_dom", "wspo/f_dnz", "wspo/groups_verified", "wspo/n_g"):
    chk(f"{k} survives the crossing", abs(dec[k] - driver_diag[k]) < 1e-6,
        got=dec.get(k), want=driver_diag.get(k))
# and it reaches the LOSS metrics, which are what wandb sees
W.set_worker_bands(epT, enT, diag=dec)
_, mT = W.compute_policy_loss_wspo(old_log_prob=torch.zeros(8, L), log_prob=torch.zeros(8, L),
                                   advantages=advT, response_mask=mask.bool(),
                                   loss_agg_mode="seq-mean-token-mean", config=cfg)
chk("d_tilde_dom + f_dnz land in the LOSS metric dict (-> actor/wspo/* in wandb)",
    "wspo/d_tilde_dom" in mT and "wspo/f_dnz" in mT,
    got=[k for k in ("wspo/d_tilde_dom","wspo/f_dnz","wspo/groups_verified") if k in mT])
# NEGATIVE CONTROL: no tensor -> empty, not a crash and not stale values
chk("NEGATIVE CONTROL: absent tensor decodes to {} (no crash, no stale)",
    W.decode_diag(None) == {}, got=W.decode_diag(None))

print("12. P7/Q-era restorations: f_dnz / n_dnz_groups / ell_tau_mean")
os.environ["WSPO_QFLOOR"] = "1"; W._H_STATE = None
advF, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
dF = W.last_diagnostics(); epF, enF = W.pop_last_bands()
# floored: q=max(.5,p) -> dtil_g==0 only at p_g==1. g0 p=.25 -> q=.5 -> dtil=1 ; g1 p=.75 -> dtil=.75
chk("f_dnz = 1.0 when the floor keeps every group non-zero", abs(dF["wspo/f_dnz"] - 1.0) < 1e-12,
    got=dF["wspo/f_dnz"], want=1.0)
chk("n_dnz_groups = 2", dF["wspo/n_dnz_groups"] == 2.0, got=dF["wspo/n_dnz_groups"], want=2.0)
# an all-correct group has p_g=1 -> q=1 -> dtil=0 : the (1-f_dnz) floor population
R2 = torch.tensor([1.,1.,1.,1., 1.,0.,0.,0.]); tlr2 = torch.zeros(8, L); tlr2[:, -1] = R2
W._H_STATE = None
W.compute_wspo_advantage(token_level_rewards=tlr2, response_mask=mask, index=idx)
d2 = W.last_diagnostics(); W.pop_last_bands()
chk("‼ all-correct group lands in the (1-f_dnz) floor: f_dnz = 0.5",
    abs(d2["wspo/f_dnz"] - 0.5) < 1e-12, got=d2["wspo/f_dnz"], want=0.5)
chk("n_dnz_groups drops to 1", d2["wspo/n_dnz_groups"] == 1.0, got=d2["wspo/n_dnz_groups"], want=1.0)
# NEGATIVE CONTROL: unfloored, an all-WRONG group ALSO has d_hat=0 -> f_dnz must differ
os.environ["WSPO_QFLOOR"] = "0"; W._H_STATE = None
R3 = torch.tensor([0.,0.,0.,0., 1.,0.,0.,0.]); tlr3 = torch.zeros(8, L); tlr3[:, -1] = R3
W.compute_wspo_advantage(token_level_rewards=tlr3, response_mask=mask, index=idx)
d3 = W.last_diagnostics(); W.pop_last_bands()
chk("NEGATIVE CONTROL: unfloored, all-wrong group also has d_hat=0 (f_dnz=0.5)",
    abs(d3["wspo/f_dnz"] - 0.5) < 1e-12, got=d3["wspo/f_dnz"], want=0.5)
os.environ["WSPO_QFLOOR"] = "1"; W._H_STATE = None
adv12, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
e12, n12 = W.pop_last_bands(); W.set_worker_bands(e12, n12)
_, m12 = W.compute_policy_loss_wspo(old_log_prob=torch.zeros(8, L), log_prob=torch.zeros(8, L),
                                    advantages=adv12, response_mask=mask.bool(),
                                    loss_agg_mode="seq-mean-token-mean", config=cfg)
chk("ell_tau_mean emitted and finite", math.isfinite(m12["wspo/ell_tau_mean"]),
    got=round(m12["wspo/ell_tau_mean"], 6))

print("11. (c) per-trajectory ENTROPY reaches the shard, and cannot go stale")
import numpy as _np2
os.environ["BSPO_STATS_ENABLE"] = "1"
dde = tempfile.mkdtemp(prefix="wspo_ent_"); os.environ["BSPO_STATS_DUMP_DIR"] = dde
ent = _np2.array([0.11,0.22,0.33,0.44,0.55,0.66,0.77,0.88], dtype=_np2.float32)
W.set_traj_extra(entropy_traj=ent)
W._H_STATE = None
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx); W.pop_last_bands()
ze = sorted(glob.glob(os.path.join(dde, "*.npz")))
z0 = _np2.load(ze[0], allow_pickle=True)
chk("entropy_traj present in shard", "entropy_traj" in z0.files, got=[k for k in z0.files if "entropy" in k])
chk("entropy values are the ones the trainer captured",
    _np2.allclose(z0["entropy_traj"], ent), got=list(z0["entropy_traj"][:3]), want=list(ent[:3]))
# ‼ consumed-on-read: a SECOND iteration without a new capture must NOT reuse step 1's values
W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx); W.pop_last_bands()
z1 = _np2.load(sorted(glob.glob(os.path.join(dde, "*.npz")))[1], allow_pickle=True)
chk("NEGATIVE CONTROL: stale entropy is NOT carried into the next shard",
    "entropy_traj" not in z1.files, got=[k for k in z1.files if "entropy" in k], want="absent")
os.environ["BSPO_STATS_ENABLE"] = "0"

print("10. indept manifest: identity, both counters, tree pin, 2x2 clip, s_tau quantiles")
import numpy as _np
os.environ["WSPO_GIT_SHA"] = "abc123def456"
os.environ["BSPO_STATS_ENABLE"] = "1"
dd2 = tempfile.mkdtemp(prefix="wspo_manifest_")
os.environ["BSPO_STATS_DUMP_DIR"] = dd2
# updates_per_batch is derived from the ENV in production (train_batch/mini_batch),
# not passed in -- the test must exercise the real mechanism, not a stale one.
os.environ["WSPO_TRAIN_BATCH_SIZE"] = "2048"; os.environ["WSPO_MINI_BATCH"] = "256"
W.set_traj_meta(global_steps=808,
                problem_idx=_np.array([11,11,11,11,22,22,22,22], dtype=_np.int64),
                ds_code=_np.zeros(8, dtype=_np.int64),
                ds_uniques=_np.array(["dapo_math"], dtype=object))
W._H_STATE = None
advM, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
epM, enM = W.pop_last_bands()
zf = sorted(glob.glob(os.path.join(dd2, "*.npz")))
chk("manifest shard written", len(zf) == 1, got=len(zf), want=1)
if zf:
    z = _np.load(zf[0], allow_pickle=True)
    chk("stable problem_idx stored (11/22, not batch-local uid)",
        list(z["problem_idx"][:8]) == [11,11,11,11,22,22,22,22], got=list(z["problem_idx"][:8]))
    chk("BOTH counters present: acount + global_steps",
        int(z["acount"]) == 1 and int(z["global_steps"]) == 808,
        got=(int(z["acount"]), int(z["global_steps"])), want=(1, 808))
    chk("updates_per_batch makes the axis conversion self-describing", int(z["updates_per_batch"]) == 8,
        got=int(z["updates_per_batch"]), want=8)
    chk("tree pinned by git_sha", str(z["git_sha"]) == "abc123def456", got=str(z["git_sha"]))
    chk("data_source recoverable", str(z["data_source_uniques"][0]) == "dapo_math",
        got=str(z["data_source_uniques"][0]))
os.environ["BSPO_STATS_ENABLE"] = "0"

# 2x2 clip counters + quantiles: drive positive-adv traj ABOVE and negative-adv BELOW
W.set_worker_bands(epM, enM)
_r = torch.where(advM[:, 0] > 0, torch.tensor(1.30), torch.tensor(0.70))
_, mQ = W.compute_policy_loss_wspo(old_log_prob=torch.zeros(8, L),
                                   log_prob=torch.log(_r).unsqueeze(-1).expand(8, L).contiguous(),
                                   advantages=advM, response_mask=mask.bool(),
                                   loss_agg_mode="seq-mean-token-mean", config=cfg)
chk("2x2: adv>0 clipped ABOVE only", mQ["wspo/cf_pos_above"] == 1.0 and mQ["wspo/cf_pos_below"] == 0.0,
    got=(mQ["wspo/cf_pos_above"], mQ["wspo/cf_pos_below"]), want=(1.0, 0.0))
chk("2x2: adv<0 clipped BELOW only", mQ["wspo/cf_neg_below"] == 1.0 and mQ["wspo/cf_neg_above"] == 0.0,
    got=(mQ["wspo/cf_neg_below"], mQ["wspo/cf_neg_above"]), want=(1.0, 0.0))
chk("2x2 sums back to cf_all (no double count)",
    abs((mQ["wspo/cf_pos_above"] + mQ["wspo/cf_pos_below"]) / 2
        + (mQ["wspo/cf_neg_above"] + mQ["wspo/cf_neg_below"]) / 2 - mQ["wspo/cf_all"]) < 1e-9,
    got=mQ["wspo/cf_all"])
chk("s_tau quantile vector ordered p50<=p90<=p99<=max",
    mQ["wspo/s_tau_p50"] <= mQ["wspo/s_tau_p90"] <= mQ["wspo/s_tau_p99"] <= mQ["wspo/s_tau_max"],
    got=[round(mQ[f"wspo/s_tau_{k}"], 4) for k in ("p50","p90","p99","max")])

print("9. driver->worker DIAGNOSTICS crossing (they were a silent no-op before)")
W._H_STATE = None
adv9, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
ep9, en9 = W.pop_last_bands()
diag = W.last_diagnostics()                       # what the DRIVER produced
chk("driver produced the 12 diagnostics + batch_B", len(diag) >= 12, got=len(diag))
chk("wspo/batch_B present and correct", diag.get("wspo/batch_B") == 8.0,
    got=diag.get("wspo/batch_B"), want=8.0)
chk("wspo/n_groups == 2, wspo/n_g == 4",
    diag.get("wspo/n_groups") == 2.0 and diag.get("wspo/n_g") == 4.0,
    got=(diag.get("wspo/n_groups"), diag.get("wspo/n_g")), want=(2.0, 4.0))
# simulate the worker: a FRESH module state with no driver diag, band handed off WITH diag
W._LAST_DIAG = {}                                  # this is what a worker process sees
W.set_worker_bands(ep9, en9, diag=diag)
_, m9 = W.compute_policy_loss_wspo(old_log_prob=torch.zeros(8, L), log_prob=torch.zeros(8, L),
                                   advantages=adv9, response_mask=mask.bool(),
                                   loss_agg_mode="seq-mean-token-mean", config=cfg)
chk("diagnostics REACH the loss metrics despite an empty worker global",
    m9.get("wspo/d_tilde_dom") is not None and m9.get("wspo/p_g_mean") is not None,
    got=[k for k in ("wspo/d_tilde_dom","wspo/p_g_mean","wspo/n_g","wspo/batch_B") if k in m9])
# NEGATIVE CONTROL: without the handoff they must vanish again (the pre-fix behaviour)
W._LAST_DIAG = {}
W.set_worker_bands(ep9, en9)                       # no diag
_, m10 = W.compute_policy_loss_wspo(old_log_prob=torch.zeros(8, L), log_prob=torch.zeros(8, L),
                                    advantages=adv9, response_mask=mask.bool(),
                                    loss_agg_mode="seq-mean-token-mean", config=cfg)
chk("NEGATIVE CONTROL: no handoff -> diagnostics absent (reproduces the old bug)",
    "wspo/d_tilde_dom" not in m10, got=[k for k in m10 if "d_tilde" in k])

print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
sys.exit(1 if FAIL else 0)
