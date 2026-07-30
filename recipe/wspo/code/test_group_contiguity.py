#!/usr/bin/env python3
"""Group-contiguity guard: does it fire on scattered groups, and stay quiet on intact ones?

The point of this guard is that the pre-existing equal-size assert CANNOT see the
failure: a permutation preserves n_g exactly. Check 3 below demonstrates that gap.
"""
import os, sys
os.environ.setdefault("WSPO_DELTA_POS", "7.013716e-03")
os.environ.setdefault("WSPO_DELTA_NEG", "6.491180e-03")
os.environ.setdefault("WSPO_GAMMA", "0.80"); os.environ.setdefault("WSPO_QFLOOR", "1")
os.environ["BSPO_STATS_ENABLE"] = "0"; os.environ.pop("WSPO_ALLOW_FRAGMENTED_GROUPS", None)
import numpy as np, torch, recipe.wspo.code.core_algos as W

FAIL = []
def chk(n, c, got="", want=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}" + (f"   got={got} want={want}" if got != "" else ""))
    if not c: FAIL.append(n)

L = 5
R = torch.tensor([1., 0., 0., 0.,  1., 1., 1., 0.])
tlr = torch.zeros(8, L); tlr[:, -1] = R
mask = torch.ones(8, L)

INTACT    = np.array(["g0"]*4 + ["g1"]*4)          # contiguous blocks (repeat interleave=True)
SCATTERED = np.array(["g0","g1"]*4)                # same SIZES, groups interleaved (a reorder)

def run(idx):
    W._H_STATE = None
    out = W.compute_wspo_advantage(token_level_rewards=tlr, response_mask=mask, index=idx)
    W.pop_last_bands()
    return out

print("1. intact (contiguous) groups pass")
try:
    run(INTACT); chk("intact order accepted", True)
except AssertionError as e:
    chk("intact order accepted", False, got=str(e)[:90])

print("2. ‼ scattered groups REJECTED, and the message names the cause")
try:
    run(SCATTERED); chk("scattered order REJECTED", False, got="no assert raised")
except AssertionError as e:
    msg = str(e)
    chk("scattered order REJECTED", "NOT CONTIGUOUS" in msg)
    chk("message names balance_batch as the likely cause", "balance_batch" in msg)

print("3. ‼ THE COVERAGE GAP: the pre-existing equal-size assert cannot see this")
n_g = torch.bincount(torch.tensor([0,1]*4), minlength=2)
chk("scattered batch has EQUAL group sizes (old assert would pass)",
    int(n_g.min()) == int(n_g.max()) == 4, got=n_g.tolist(), want=[4, 4])

print("4. override escape hatch works, and only when set")
os.environ["WSPO_ALLOW_FRAGMENTED_GROUPS"] = "1"
try:
    run(SCATTERED); chk("override lets a deliberate experiment through", True)
except AssertionError as e:
    chk("override lets a deliberate experiment through", False, got=str(e)[:80])
os.environ["WSPO_ALLOW_FRAGMENTED_GROUPS"] = "0"
try:
    run(SCATTERED); chk("guard re-arms when override cleared", False, got="no assert")
except AssertionError:
    chk("guard re-arms when override cleared", True)

print("5. non-divisible batch rejected")
try:
    W._H_STATE = None
    W.compute_wspo_advantage(token_level_rewards=tlr[:6], response_mask=mask[:6],
                             index=np.array(["g0"]*4 + ["g1"]*2))
    chk("ragged group sizes rejected", False, got="no assert")
except AssertionError:
    chk("ragged group sizes rejected", True)

print("6. ‼ UNIFORM TRUNCATION -- contiguity alone CANNOT see it")
# Every group contributes 4 of its true 8 rollouts: n_g uniform, blocks contiguous.
os.environ.pop("WSPO_ROLLOUT_N", None)
try:
    run(INTACT)                      # n_g = 4 everywhere, contiguous -> looks fine
    chk("without WSPO_ROLLOUT_N the fragment is ACCEPTED (this is the hole)", True)
except AssertionError as e:
    chk("without WSPO_ROLLOUT_N the fragment is ACCEPTED (this is the hole)", False, got=str(e)[:70])

os.environ["WSPO_ROLLOUT_N"] = "8"   # true group size is 8, batch only shows 4 each
try:
    run(INTACT)
    chk("WITH WSPO_ROLLOUT_N=8 the truncation is CAUGHT", False, got="no assert")
except AssertionError as e:
    chk("WITH WSPO_ROLLOUT_N=8 the truncation is CAUGHT", "!= rollout.n" in str(e))
    chk("message says p_g would be a FRAGMENT estimator", "FRAGMENT" in str(e))

os.environ["WSPO_ROLLOUT_N"] = "4"   # matches what is present
try:
    run(INTACT); chk("correct expected size accepted", True)
except AssertionError as e:
    chk("correct expected size accepted", False, got=str(e)[:70])

print("7. the verification RESULT is emitted (a pass must leave evidence)")
d = W.last_diagnostics()
for k, want in [("wspo/groups_verified", 1.0), ("wspo/groups_contiguous", 1.0),
                ("wspo/n_g_expected", 4.0), ("wspo/n_g", 4.0), ("wspo/batch_B", 8.0),
                ("wspo/n_groups", 2.0)]:
    chk(f"{k} emitted = {want}", d.get(k) == want, got=d.get(k), want=want)

print("8. under the override, the result reports UNVERIFIED rather than lying")
os.environ["WSPO_ALLOW_FRAGMENTED_GROUPS"] = "1"; os.environ["WSPO_ROLLOUT_N"] = "8"
run(INTACT)
d2 = W.last_diagnostics()
chk("groups_verified = 0 when the override bypasses the check", d2.get("wspo/groups_verified") == 0.0,
    got=d2.get("wspo/groups_verified"), want=0.0)
os.environ["WSPO_ALLOW_FRAGMENTED_GROUPS"] = "0"; os.environ.pop("WSPO_ROLLOUT_N", None)

print("9. ‼ p_dom: EVERY group check passes on a SUBSET OF WHOLE GROUPS")
# 2 whole groups of 4. All group-level guards are satisfied. But if the true batch is
# 4 groups, p_dom here is a domain estimator over half the data -- and nothing above sees it.
os.environ["WSPO_ROLLOUT_N"] = "4"
os.environ.pop("WSPO_TRAIN_BATCH_SIZE", None)
try:
    run(INTACT)
    d = W.last_diagnostics()
    chk("group checks all GREEN on the subset", d.get("wspo/groups_contiguous") == 1.0 and d.get("wspo/n_g") == 4.0,
        got=(d.get("wspo/groups_contiguous"), d.get("wspo/n_g")))
    chk("...yet only 2 of the true 4 groups are present (B=8, not 16)", d.get("wspo/batch_B") == 8.0,
        got=d.get("wspo/batch_B"), want=8.0)
except AssertionError as e:
    chk("group checks all GREEN on the subset", False, got=str(e)[:70])

os.environ["WSPO_TRAIN_BATCH_SIZE"] = "4"     # 4 prompts x 4 rollouts = 16 expected
try:
    run(INTACT); chk("incomplete batch CAUGHT once expectation is supplied", False, got="no assert")
except AssertionError as e:
    chk("incomplete batch CAUGHT once expectation is supplied", "!= train_batch_size" in str(e))
    chk("message flags the d~(dom) EMA horizon too", "EMA horizon" in str(e))

os.environ["WSPO_TRAIN_BATCH_SIZE"] = "2"     # 2 x 4 = 8 == B
try:
    run(INTACT)
    d = W.last_diagnostics()
    chk("complete batch accepted", True)
    chk("wspo/batch_complete = 1 and batch_B_expected = 8",
        d.get("wspo/batch_complete") == 1.0 and d.get("wspo/batch_B_expected") == 8.0,
        got=(d.get("wspo/batch_complete"), d.get("wspo/batch_B_expected")), want=(1.0, 8.0))
    chk("groups_verified now spans ALL FOUR checks", d.get("wspo/groups_verified") == 1.0,
        got=d.get("wspo/groups_verified"), want=1.0)
except AssertionError as e:
    chk("complete batch accepted", False, got=str(e)[:80])
os.environ.pop("WSPO_TRAIN_BATCH_SIZE", None); os.environ.pop("WSPO_ROLLOUT_N", None)

print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
sys.exit(1 if FAIL else 0)
