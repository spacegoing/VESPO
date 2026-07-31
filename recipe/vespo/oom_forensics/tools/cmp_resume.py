import re, sys, os
L="/mnt/public_02/lichang93/jd_b200/vespo_dev/logs_sco"
RUNS={"resumed":"lichang-vespo-paper-n8-valn32-0730d.r0.log",
      "scratch":"lichang-vespo-paper-n8-valn32-scratch-0730d.r0.log"}
BENCH=["amc23","aime25","aime_2024","MATH-500"]
def series(path):
    assert os.path.exists(path), f"FATAL missing {path}"
    raw=open(path,'rb').read().decode('utf-8','replace')
    out=[]; step=None
    for line in raw.splitlines():
        m=re.search(r"'global_steps':\s*(\d+)", line) or re.search(r"(\d+)/1504 \[", line)
        if m: step=int(m.group(1))
        vals={}
        for b in BENCH:
            mm=re.search(rf"val-core/[^ ]*{re.escape(b)}[^ ]*/acc/mean@32:([0-9.]+)", line)
            if mm: vals[b]=float(mm.group(1))
        if vals: out.append((step,vals))
    # merge entries sharing a step
    merged={}
    for s,v in out:
        merged.setdefault(s,{}).update(v)
    return dict(sorted(merged.items()))
S={k:series(os.path.join(L,v)) for k,v in RUNS.items()}
for k,v in S.items(): print(f"{k}: {len(v)} validation points, steps {list(v)[:8]}")
common=sorted(set(S["resumed"])&set(S["scratch"]))
print(f"\nmatched steps: {common if common else 'NONE YET (runs are at different steps)'}")
if common:
    print(f"\n{'step':>6} {'bench':<10} {'resumed':>8} {'scratch':>8} {'delta':>7}")
    for s in common:
        for b in BENCH:
            r=S['resumed'][s].get(b); c=S['scratch'][s].get(b)
            if r is not None and c is not None:
                print(f"{s:>6} {b:<10} {r:>8.4f} {c:>8.4f} {r-c:>+7.4f}")
else:
    print("\nlatest point each:")
    for k,v in S.items():
        s=max(v); print(f"  {k:<8} step {s}: " + " ".join(f"{b}={v[s].get(b)}" for b in BENCH if b in v[s]))
