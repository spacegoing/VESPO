"""Bound checkpoint disk usage for the running VESPO jobs, without restarting them.

The sync recipe saves every rollout batch (`trainer.save_freq=1`) at ~398 GiB per
checkpoint and verl keeps them all, so a full epoch (874 batches) would be ~341 TB per
run on a shared PFS that is already 88% full. `trainer.max_ckpt_to_keep` can only be set
at submit time, so for jobs that are ALREADY RUNNING this janitor does the same job from
the outside: keep the newest K checkpoints per run, delete the rest.

Safety rules (all of them matter — this deletes terabytes):
  * only ever touches directories matching exactly `global_step_<int>`;
  * keeps the newest K by step number;
  * never deletes the step recorded in `latest_checkpointed_iteration.txt`, whatever K says;
  * skips any directory modified within `--min-age` seconds, so a checkpoint currently
    being written is never removed;
  * `--dry-run` prints the plan and touches nothing.

Usage:
  python ckpt_janitor.py --root <checkpoints/project> --keep 3 --dry-run
  python ckpt_janitor.py --root <checkpoints/project> --keep 3
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

STEP_RE = re.compile(r"^global_step_(\d+)$")


def du_bytes(path: str) -> int:
    try:
        out = subprocess.run(["du", "-sb", path], capture_output=True, text=True, timeout=600).stdout
        return int(out.split()[0])
    except Exception:
        return 0


def prune_run(run_dir: str, keep: int, min_age: int, dry: bool) -> tuple[int, int]:
    entries = []
    for name in os.listdir(run_dir):
        m = STEP_RE.match(name)
        if m:
            entries.append((int(m.group(1)), os.path.join(run_dir, name)))
    if not entries:
        return 0, 0
    entries.sort(key=lambda t: t[0])

    protected = set()
    tracker = os.path.join(run_dir, "latest_checkpointed_iteration.txt")
    if os.path.exists(tracker):
        try:
            protected.add(int(open(tracker).read().strip()))
        except Exception:
            # unreadable tracker -> protect everything rather than guess
            print(f"  !! unreadable tracker in {run_dir}; skipping this run", flush=True)
            return 0, 0

    keep_steps = {s for s, _ in entries[-keep:]} | protected
    now = time.time()
    n_del = 0
    freed = 0
    for step, path in entries:
        if step in keep_steps:
            continue
        age = now - os.path.getmtime(path)
        if age < min_age:
            print(f"  .. skip global_step_{step} (age {age:.0f}s < {min_age}s)", flush=True)
            continue
        size = du_bytes(path)
        if dry:
            print(f"  [dry] would delete global_step_{step}  ({size / 2**30:.0f} GiB)", flush=True)
        else:
            try:
                shutil.rmtree(path)
                print(f"  deleted global_step_{step}  ({size / 2**30:.0f} GiB)", flush=True)
            except Exception as e:
                print(f"  !! failed global_step_{step}: {e}", flush=True)
                continue
        n_del += 1
        freed += size
    return n_del, freed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir containing one subdir per run")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--min-age", type=int, default=900, help="seconds; never delete newer than this")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.keep < 1:
        sys.exit("--keep must be >= 1")

    total_del = total_freed = 0
    for name in sorted(os.listdir(args.root)):
        run_dir = os.path.join(args.root, name)
        if not os.path.isdir(run_dir):
            continue
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
        d, f = prune_run(run_dir, args.keep, args.min_age, args.dry_run)
        total_del += d
        total_freed += f
    verb = "would free" if args.dry_run else "freed"
    print(f"== {total_del} checkpoints, {verb} {total_freed / 2**40:.2f} TiB ==", flush=True)


if __name__ == "__main__":
    main()
