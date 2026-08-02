"""How many benchmark answers CAN'T be scored correct, even by a perfect model?

VESPO's reward function does `verify(parse(ground_truth), parse(model_output))`. If
`parse(ground_truth)` comes back empty or mangled, `verify` returns False no matter what the
model wrote -- the item is unwinnable, and the benchmark's reported accuracy is capped below
100% by a scoring artifact rather than by the model.

Test: for every item, feed the reward function a PERFECT model answer -- the gold string itself,
in \\boxed{}, which is the format the prompt asks for -- and see whether it scores 1.0.
Anything that scores 0 here is unwinnable.
"""
import sys

import pyarrow.parquet as pq
from math_verify import parse, verify

ROOT = "/data"
SETS = [
    ("math500", "test.parquet"),
    ("aime_2024", "test.parquet"),
    ("aime25", "test.parquet"),
    ("amc23", "test.parquet"),
]

for name, fn in SETS:
    rows = pq.read_table(f"{ROOT}/{name}/{fn}").to_pylist()
    unwinnable, examples = 0, []
    for r in rows:
        gold = r["reward_model"]["ground_truth"]
        try:
            gp = parse(gold, parsing_timeout=30)
            pp = parse("The answer is $\\boxed{" + str(gold) + "}$.", parsing_timeout=30)
            ok = bool(verify(gp, pp, timeout_seconds=30))
        except Exception as e:  # the reward fn swallows these into score 0.0 too
            ok = False
            gp = f"[EXC {type(e).__name__}]"
        if not ok:
            unwinnable += 1
            if len(examples) < 6:
                examples.append((gold, str(gp)[:48]))
    n = len(rows)
    print(f"{name:<12} {n:>4} items | unwinnable {unwinnable:>3} ({100*unwinnable/n:5.1f}%) "
          f"| ceiling {100*(n-unwinnable)/n:5.1f}%")
    for g, gp in examples:
        print(f"                 gold={g!r:<44} parse->{gp}")
    sys.stdout.flush()
