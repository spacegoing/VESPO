import re, os, sys
BASE="/mnt/public_02/lichang93/jd_b200/vespo_dev"
OUT=os.path.join(BASE,"oom_forensics")
RUNS=[("pt-wx1ewnu9","logs_sco/lichang-vespo-paper-n8-valn32-0730.r0.log"),
      ("pt-jbexb1fc","logs_sco/lichang-vespo-paper-n8-valn32-scratch-0730c.r0.log")]
ANSI=re.compile(r'\x1b\[[0-9;]*m')
for run,rel in RUNS:
    p=os.path.join(BASE,rel)
    assert os.path.exists(p), f"FATAL missing {p}"
    lines=open(p,'rb').read().decode('utf-8','replace').splitlines()
    clean=[ANSI.sub('',l) for l in lines]
    # every index that starts an exception block or is an OOM message
    tb=[i for i,l in enumerate(clean) if 'Traceback (most recent call last)' in l]
    oom=[i for i,l in enumerate(clean) if 'OutOfMemoryError' in l]
    if not oom: continue
    first=min(oom)
    # block = from the last Traceback at/before the first OOM, extended to cover the
    # whole contiguous exception region (all chained RayTaskError frames)
    start=max([t for t in tb if t<=first], default=max(0,first-60))
    start=max(0,start-40)                     # include the call that triggered it
    end=min(len(clean), max(oom[:200])+30)    # cover the retry burst
    out=os.path.join(OUT,f"oom_0730_vespo_{run}.log")
    with open(out,'w') as fh:
        fh.write(f"# FULL untruncated OOM extract\n# run_id : {run}\n# source : {rel}\n")
        fh.write(f"# source lines {start+1}..{end} of {len(clean)} (ANSI stripped, nothing else altered)\n")
        fh.write(f"# total OutOfMemoryError occurrences in file: {len(oom)}\n")
        fh.write(f"# first occurrence at source line {first+1}\n"+"#"*100+"\n")
        fh.write("\n".join(clean[start:end])+"\n")
    print(f"{run}: wrote {out}  ({end-start} lines, {len(oom)} OOM hits, first at line {first+1})")
    # also dump every DISTINCT oom message (they differ per rank -> memory census)
    seen={}
    for i in oom:
        m=re.search(r'Tried to allocate ([\d.]+) GiB.*?of which ([\d.]+) (GiB|MiB) is free.*?this process has ([\d.]+) GiB memory in use\. Process (\d+) has ([\d.]+) GiB', clean[i])
        if m: seen.setdefault(m.groups(),0); seen[m.groups()]+=1
    cen=os.path.join(OUT,f"oom_0730_vespo_{run}_memory_census.txt")
    with open(cen,'w') as fh:
        fh.write("alloc_GiB  free  unit  this_proc_GiB  other_pid  other_proc_GiB  count\n")
        for k,v in sorted(seen.items(), key=lambda x:-x[1]):
            fh.write("  ".join(k)+f"  x{v}\n")
    print(f"   census: {cen} ({len(seen)} distinct)")
