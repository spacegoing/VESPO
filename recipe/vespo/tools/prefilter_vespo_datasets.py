"""Pre-apply verl's `filter_overlong_prompts` offline, so the runs can skip it.

WHY: RLHFDataset.maybe_filter_out_long_prompts() re-tokenises every row at startup with
`num_proc=data.filter_overlong_prompts_workers` (default 1). For VESPO's dapo_math train
split (1,791,700 rows) that is ~6 minutes of single-core work burned on 64-128 idle GPUs,
on every single run and every restart.

WHAT: reproduce the predicate EXACTLY, then write filtered parquet files that the run
scripts point at with `data.filter_overlong_prompts=False`.

The predicate, verbatim from verl/utils/dataset/rl_dataset.py (text-only branch, i.e.
processor is None, which is the case for math RL):

    apply_kwargs = dict(**apply_chat_template_kwargs)      # {} by default
    if tool_schemas is not None: apply_kwargs["tools"] = tool_schemas   # None here
    apply_kwargs.pop("tokenize", None); .pop("return_dict", None); .pop("return_tensors", None)
    tokenized = tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True,
                                              tokenize=True, **apply_kwargs)
    keep = len(normalize_token_ids(tokenized)) <= max_prompt_length

We import the real `normalize_token_ids` and use the real tokenizer, and we run this inside
the training image, so the tokenizer/transformers versions match the run exactly.

Row ORDER is preserved by datasets.filter, and `num_proc` only changes sharding, not the
surviving set — so the resulting dataset is identical to what the run would have produced
in-flight, and `+data.seed=42` therefore yields identical batches.

Usage (inside verl:vespo-0729b, repo mounted at /repo):
    python prefilter_vespo_datasets.py [--num-proc 64]
"""

import argparse
import json
import os
import time

SRC_ROOT = "/mnt/public_02/lichang93/jd_b200/datasets/vespo"
DST_ROOT = "/mnt/public_02/lichang93/jd_b200/datasets/vespo_filtered"
MODEL_PATH = "/mnt/public_02/lichang93/jd_b200/models/Qwen3-30B-A3B-Base"

# max_prompt_length is 1024 in BOTH run scripts (sync vespo_N_8.sh and async
# vespo_S_1.0_N_4.sh), and prompt_key is "prompt" in both.
MAX_PROMPT_LENGTH = 1024
PROMPT_KEY = "prompt"

SPLITS = [
    ("dapo_math", "train.parquet"),
    ("amc23", "test.parquet"),
    ("aime25", "test.parquet"),
    ("aime_2024", "test.parquet"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-proc", type=int, default=64)
    args = ap.parse_args()

    import datasets
    from transformers import AutoTokenizer

    from verl.utils.tokenizer import normalize_token_ids

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print(f"tokenizer: {type(tokenizer).__name__}  vocab={tokenizer.vocab_size}")

    max_prompt_length = MAX_PROMPT_LENGTH
    prompt_key = PROMPT_KEY

    def doc2len(doc) -> int:
        try:
            tokenized_prompt = tokenizer.apply_chat_template(
                doc[prompt_key], add_generation_prompt=True, tokenize=True
            )
            return len(normalize_token_ids(tokenized_prompt))
        except Exception:
            import traceback

            print("Error processing one of the samples, skipping...")
            traceback.print_exc()
            return max_prompt_length + 1

    manifest = {
        "max_prompt_length": max_prompt_length,
        "prompt_key": prompt_key,
        "model_path": MODEL_PATH,
        "predicate": "len(normalize_token_ids(apply_chat_template(prompt, add_generation_prompt=True, tokenize=True))) <= max_prompt_length",
        "splits": {},
    }

    for name, fname in SPLITS:
        src = os.path.join(SRC_ROOT, name, fname)
        dst_dir = os.path.join(DST_ROOT, name)
        dst = os.path.join(dst_dir, fname)
        os.makedirs(dst_dir, exist_ok=True)

        t0 = time.time()
        ds = datasets.load_dataset("parquet", data_files=src, split="train")
        before = len(ds)
        nproc = min(args.num_proc, max(1, before // 1000)) or 1
        out = ds.filter(
            lambda doc: doc2len(doc) <= max_prompt_length,
            num_proc=nproc,
            desc=f"Filtering prompts longer than {max_prompt_length} tokens",
        )
        after = len(out)
        out.to_parquet(dst)
        dt = time.time() - t0
        print(
            f"{name:12s} {before:>9,} -> {after:>9,} rows "
            f"(dropped {before - after:,} = {100 * (before - after) / max(before, 1):.3f}%) "
            f"in {dt:.1f}s  -> {dst}"
        )
        manifest["splits"][name] = {
            "src": src,
            "dst": dst,
            "rows_before": before,
            "rows_after": after,
            "dropped": before - after,
        }

    os.makedirs(DST_ROOT, exist_ok=True)
    with open(os.path.join(DST_ROOT, "FILTER_MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nmanifest -> {os.path.join(DST_ROOT, 'FILTER_MANIFEST.json')}")


if __name__ == "__main__":
    main()
