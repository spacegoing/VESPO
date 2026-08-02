#!/usr/bin/env python3
"""Stitch VESPO validation curves across resumed segments and compare runs.

A long VESPO run is not one log. `resume_mode=auto` means a chain of sco jobs share one
`trainer.default_local_dir` / `experiment_name`, and each job writes its own pod log, so the full
curve only exists once the segments are merged. This tool groups every log by the experiment name
it actually printed (the last path component of `default_local_dir`), merges validation points by
step, and prints one continuous curve per chain.

Metric: `val-core/<data_source>/acc/mean@<k>` — the paper's avg@k. Note there is NO trailing
`/mean`; a regex that requires one silently matches `best@k`, which is best-of-k and
systematically optimistic.

    python3 refract_ops/compare_curves.py
"""
import glob
import os
import re
import subprocess

VESPO_DEV = "/mnt/public_02/lichang93/jd_b200/vespo_dev"
# ORIGIN COPY (2026-08-01): the run under test here is the UNPORTED tree on the fork-point-era
# image, not a refract variant. The reference glob is unchanged, so this still compares against
# the same stitched `_scratch` chain (27 points, batch 33 -> 836, avg 61.13, MATH-500 73.66).
OPS = f"{VESPO_DEV}/VESPO_origin/origin_ops"

UNDER_TEST = {
    "ORIG STACK  (aa1f3045 on vllm012.latest)": f"{OPS}/logs_sco/lichang-vespo-orig-n8-valn32-0801.r0.log",
}
REFERENCE_GLOB = f"{VESPO_DEV}/logs_sco/lichang-vespo-paper-n8-valn32*.r0.log"

PAPER = {"aime25": 44.3, "aime_2024": 59.6, "amc23": 91.4, "MATH-500": 84.8}
BENCH = ["aime25", "aime_2024", "amc23", "MATH-500"]

STEP = re.compile(r"\bstep:(\d+)\b")
VAL = re.compile(r"val-core/[^ ]*?/([A-Za-z0-9_.-]+)/acc/mean@(\d+):([0-9.]+)")
LEN = re.compile(r"response_length/mean:([0-9.]+)")
GSTEP = re.compile(r"training/global_step:(\d+)")
EXP = re.compile(r"default_local_dir=[^ ]*/([^/ ]+)")


def scan(path):
    """-> (experiment_name, {step: {bench: pct}}, {step: response_length})"""
    if not os.path.exists(path):
        return None, {}, {}
    exp, vals, lens = None, {}, {}
    for ln in subprocess.run(["strings", path], capture_output=True, text=True).stdout.splitlines():
        if exp is None and "default_local_dir=" in ln:
            m = EXP.search(ln)
            if m:
                exp = m.group(1)
        if "val-core/" in ln:
            hits = VAL.findall(ln)
            if hits:
                m = STEP.search(ln)
                rec = vals.setdefault(int(m.group(1)) if m else -1, {})
                for bench, _k, v in hits:
                    rec[bench] = float(v) * 100.0
        elif "response_length/mean" in ln and "training/global_step" in ln:
            m, s = LEN.search(ln), GSTEP.search(ln)
            if m and s:
                lens[int(s.group(1))] = float(m.group(1))
    return exp, vals, lens


def stitch(paths):
    """Merge segments sharing an experiment name -> {exp: (vals, lens, [files])}"""
    chains = {}
    for p in sorted(paths):
        exp, vals, lens = scan(p)
        if not exp:
            continue
        v, ln, files = chains.setdefault(exp, ({}, {}, []))
        v.update(vals)
        ln.update(lens)
        files.append(os.path.basename(p))
    return chains


def onset(lens, thresh=1500.0):
    """First step whose mean response length exceeds `thresh`. None if the record starts already
    long (a resumed segment that transitioned before it began) or never transitions."""
    if not lens:
        return None
    over = sorted(k for k, v in lens.items() if v > thresh)
    if not over or over[0] == min(lens):
        return None
    return over[0]


def show(name, vals, lens=None, extra=""):
    o = onset(lens or {})
    print(f"\n=== {name}" + (f"   [long-CoT onset: step {o}]" if o else "") + extra)
    if not vals:
        print("    (no validation points yet)")
        return
    print("    step   " + "".join(f"{b:>12}" for b in BENCH) + f"{'avg':>10}")
    for step in sorted(vals):
        r = vals[step]
        got = [r.get(b) for b in BENCH]
        ok = [v for v in got if v is not None]
        if not ok:
            continue
        print(f"    {step:<7d}" + "".join(f"{v:12.2f}" if v is not None else f"{'-':>12}" for v in got)
              + f"{sum(ok) / len(ok):10.2f}")
    best = {b: max((r.get(b, -1) for r in vals.values())) for b in BENCH}
    print("    best   " + "".join(f"{best[b]:12.2f}" for b in BENCH)
          + f"{sum(best.values()) / 4:10.2f}  <- best per benchmark")


def main():
    print("#" * 90)
    print("# REFERENCE — fork-tree VESPO runs, resumed segments stitched by experiment name")
    print("#" * 90)
    chains = stitch(glob.glob(REFERENCE_GLOB))
    for exp, (vals, lens, files) in sorted(chains.items(), key=lambda kv: -len(kv[1][0])):
        show(exp, vals, lens, extra=f"\n    {len(files)} segment(s): {', '.join(files)}")

    print("\n" + "#" * 90)
    print("# UNDER TEST")
    print("#" * 90)
    for label, path in UNDER_TEST.items():
        _, vals, lens = scan(path)
        show(label, vals, lens)

    print("\n=== paper targets (avg@32)")
    print("           " + "".join(f"{PAPER[b]:12.1f}" for b in BENCH) + f"{sum(PAPER.values()) / 4:10.2f}")
    print("\nEquivalence bar: <=1 pp on AIME/AMC is noise (n=30/40); MATH-500 (n=500) has the")
    print("resolving power. Across a long-CoT transition compare onset-aligned, not per-timepoint:")
    print("measured onsets differ by up to 88 steps between runs of the same tree.")


if __name__ == "__main__":
    main()
