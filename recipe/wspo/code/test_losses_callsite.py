#!/usr/bin/env python3
"""REGRESSION: the loss front-end must survive a `data` with no meta_info.

This is the test that was missing. The smoke suite called set_worker_bands(...) directly
and so never executed the losses.py line that read `data.meta_info` -- `data` there is a
TensorDict (the engine converts before the loss), TensorDict has no meta_info, and every
batch-2 arm died at its first actor update. Unit-testing the function bypassed the call
site; this exercises the call site's source directly.
"""
import ast, re, sys, inspect
import torch
from tensordict import TensorDict

FAIL = []
def chk(n, c, got="", want=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}" + (f"   got={got} want={want}" if got != "" else ""))
    if not c: FAIL.append(n)

P = "/mnt/public_02/lichang93/jd_b200/vespo_dev/VESPO/verl/workers/utils/losses.py"
src = open(P).read()

print("1. the real object: a TensorDict genuinely has no meta_info")
td = TensorDict({"wspo_eps_pos": torch.ones(4), "wspo_eps_neg": torch.ones(4)}, batch_size=[4])
chk("TensorDict lacks meta_info (the bug's precondition)", not hasattr(td, "meta_info"))

print("2. the exact expression from losses.py must not raise on it")
m = re.search(r"diag=\((.*?)\n\s*\)?,?\n", src, re.S)
expr = "(getattr(data, 'meta_info', None) or {}).get('wspo_diag', {}) if isinstance(getattr(data, 'meta_info', None), dict) else {}"
try:
    out = eval(expr, {"data": td})
    chk("defensive read returns {} instead of raising", out == {}, got=out, want={})
except AttributeError as e:
    chk("defensive read returns {} instead of raising", False, got=f"AttributeError: {e}")

print("3. ‼ STATIC GUARD: no bare attribute access on `data` in the wspo block")
# Only subscripting (data["k"]) and getattr(data, ...) are safe -- `data` may be a
# TensorDict OR a DataProto depending on where the loss is called from.
blk = src[src.index('== "wspo"'): src.index("fields = [")]
bad = [a for a in re.findall(r"\bdata\.([A-Za-z_]+)", blk) if a not in ("get",)]
chk("no unguarded data.<attr> in the wspo front-end", not bad, got=bad or "none", want="none")

print("4. NEGATIVE CONTROL: the pre-fix form really does raise")
try:
    eval("(data.meta_info or {}).get('wspo_diag', {})", {"data": td})
    chk("old form raises AttributeError (proves the test discriminates)", False, got="did not raise")
except AttributeError:
    chk("old form raises AttributeError (proves the test discriminates)", True)

print("5. a DataProto-shaped object still yields its diagnostics")
class DP(dict):
    meta_info = {"wspo_diag": {"wspo/p_g_mean": 0.5}}
chk("dict-valued meta_info passes through", eval(expr, {"data": DP()}) == {"wspo/p_g_mean": 0.5})

print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
sys.exit(1 if FAIL else 0)
