#!/usr/bin/env python3
"""Prove the per-trajectory band stays bound to ITS trajectory across reordering.

WHY THIS TEST EXISTS
`trainer.balance_batch=True` calls DataProto.reorder(), which permutes the batch so
each DP rank gets similar token counts. WSPO carries a per-trajectory band
(wspo_eps_pos/neg) that must follow its own trajectory through that permutation. A
misaligned band does NOT crash and does NOT look wrong -- it produces entirely
plausible cf/eps numbers computed against the wrong trajectories. It is only
detectable by a test that deliberately misaligns and checks the test NOTICES.
"""
import os, sys, math
os.environ.setdefault("WSPO_DELTA_POS", "7.013716e-03")
os.environ.setdefault("WSPO_DELTA_NEG", "6.491180e-03")
os.environ.setdefault("WSPO_GAMMA", "0.80"); os.environ.setdefault("WSPO_QFLOOR", "1")
os.environ["BSPO_STATS_ENABLE"] = "0"
import numpy as np, torch
import recipe.wspo.code.core_algos as W

FAIL = []
def chk(n, c, got="", want=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}" + (f"   got={got} want={want}" if got != "" else ""))
    if not c: FAIL.append(n)

class Cfg:
    policy_loss = {"loss_mode": "wspo"}; loss_agg_mode = "seq-mean-token-mean"; global_batch_info = {}
cfg = Cfg()
L = 5

# Two groups with DIFFERENT p_g => materially different bands, so a swap is visible.
# g0: 1/4 correct -> q floored to .5 -> d~(g)=1.0 (WIDEST band)
# g1: 3/4 correct -> q=.75        -> d~(g)=0.75 (narrower)
R = torch.tensor([1., 0., 0., 0.,  1., 1., 1., 0.])
tlr = torch.zeros(8, L); tlr[:, -1] = R
mask = torch.ones(8, L)
idx = np.array(["g0"] * 4 + ["g1"] * 4)

def bands_and_adv():
    W._H_STATE = None
    adv, _ = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
    ep, en = W.pop_last_bands()
    return adv, ep, en

print("1. the two groups really do get different bands (else the test proves nothing)")
adv, ep, en = bands_and_adv()
chk("g0 band != g1 band", abs(float(ep[0]) - float(ep[4])) > 1e-6,
    got=f"g0={float(ep[0]):.6e} g1={float(ep[4]):.6e}")

def run_loss(adv_, ep_, en_, ratio_scale):
    """ratio_scale: per-trajectory multiplicative drift, so clipping is trajectory-specific."""
    W.set_worker_bands(ep_, en_)
    old = torch.zeros(8, L)
    new = torch.log(ratio_scale).unsqueeze(-1).expand(8, L).contiguous()
    _, m = W.compute_policy_loss_wspo(old_log_prob=old, log_prob=new, advantages=adv_,
                                      response_mask=mask.bool(), loss_agg_mode="seq-mean-token-mean",
                                      config=cfg)
    return m

# ‼ The drift must be PER-TRAJECTORY, not uniform. With a uniform drift only the
# MULTISET of bands matters, and a permutation preserves the multiset -- so the test
# cannot distinguish aligned from misaligned. (My first version had exactly that bug;
# its negative control failed, which is the whole reason to run one.)
# Straddle: g0 drift sits BETWEEN the bands, g1 drift sits ABOVE both.
wide, narrow = float(ep[0]), float(ep[4])          # g0 wide, g1 narrow
d_g0 = 0.5 * (wide + narrow)                       # narrow < d_g0 < wide
d_g1 = wide * 1.15                                 # above both
drift = torch.tensor([1.0 + d_g0] * 4 + [1.0 + d_g1] * 4)

print("2. baseline (no reorder)")
m0 = run_loss(adv, ep, en, drift)
chk("baseline: exactly the narrow-band group clips (cf=0.5)", abs(m0["wspo/cf_all"] - 0.5) < 1e-9,
    got=round(m0["wspo/cf_all"], 4), want=0.5)

print("3. ‼ REORDER: permute trajectories AND their bands together (what DataProto.reorder does)")
perm = torch.tensor([5, 0, 7, 2, 4, 1, 6, 3])       # arbitrary cross-group permutation
mP = run_loss(adv[perm], ep[perm], en[perm], drift[perm])
chk("cf_all INVARIANT under a consistent reorder", abs(mP["wspo/cf_all"] - m0["wspo/cf_all"]) < 1e-9,
    got=round(mP["wspo/cf_all"], 6), want=round(m0["wspo/cf_all"], 6))
chk("eps_tau_mean INVARIANT under a consistent reorder",
    abs(mP["wspo/eps_tau_mean"] - m0["wspo/eps_tau_mean"]) < 1e-9,
    got=round(mP["wspo/eps_tau_mean"], 9), want=round(m0["wspo/eps_tau_mean"], 9))

print("4. ‼ NEGATIVE CONTROL: permute the bands but NOT the trajectories -> must DIFFER")
mBad = run_loss(adv, ep[perm], en[perm], drift)
chk("misaligned band CHANGES cf_all (so the test above can fail)",
    abs(mBad["wspo/cf_all"] - m0["wspo/cf_all"]) > 1e-9,
    got=round(mBad["wspo/cf_all"], 6), want=f"!= {round(m0['wspo/cf_all'], 6)}")

print("5. ‼ the silent-failure claim: a misaligned band still looks PERFECTLY PLAUSIBLE")
plausible = (0.0 <= mBad["wspo/cf_all"] <= 1.0) and math.isfinite(mBad["wspo/eps_tau_mean"]) \
            and mBad["wspo/eps_tau_mean"] > 0
chk("misaligned run emits in-range, finite, non-alarming metrics", plausible,
    got=f"cf_all={mBad['wspo/cf_all']:.4f} eps={mBad['wspo/eps_tau_mean']:.3e}")
print("      ^ this is WHY the test is needed: nothing at runtime would flag it.")

print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
sys.exit(1 if FAIL else 0)
