"""Does wrapping the gold string in $...$ before parsing recover the unwinnable items?"""
import pyarrow.parquet as pq
from math_verify import parse, verify

rows = pq.read_table("/data/math500/test.parquet").to_pylist()
def score(gold, wrap):
    g = "$" + str(gold) + "$" if wrap else str(gold)
    gp = parse(g, parsing_timeout=30)
    pp = parse("The answer is $\\boxed{" + str(gold) + "}$.", parsing_timeout=30)
    try: return bool(verify(gp, pp, timeout_seconds=30))
    except Exception: return False

for wrap in (False, True):
    bad = sum(0 if score(r["reward_model"]["ground_truth"], wrap) else 1 for r in rows)
    print(f"gold wrapped in $...$ = {str(wrap):<5} -> unwinnable {bad:>3}/500  ceiling {100*(500-bad)/500:5.1f}%")
