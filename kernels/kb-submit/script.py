"""
Kernel 3: kb-submit — turn kb-predict's outputs into final, validated submission files.

- matching_results.tsv: copied as-is (source1_entity_id, matched_entity_ids).
- candidate_pairs.tsv: copied as-is (official format: comma-joined candidate_entity_ids per S1).
- Runs the organisers' validate_submission.py and zips both files for a single download.
"""

import os
import shutil
import subprocess
import time
import zipfile

subprocess.run("pip install -q polars", shell=True)
import polars as pl

WORK = "/kaggle/working"
OUT = f"{WORK}/output"
os.makedirs(OUT, exist_ok=True)


def log(*a):
    """Timestamped logger."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find(name, must_contain=""):
    """Locate a file by name anywhere under /kaggle/input (optionally path must contain a substring)."""
    for root, _, files in os.walk("/kaggle/input"):
        if name in files and must_contain in root:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


src_match = find("matching_results.tsv", "kb-predict")
src_cand = find("candidate_pairs.tsv", "kb-predict")
validator = find("validate_submission.py")
test_s1 = find("test_source1.tsv")
log("inputs:", src_match, src_cand, validator)

# matching_results: copy through, sanity-check against the test S1 list
shutil.copy(src_match, f"{OUT}/matching_results.tsv")
mr = pl.read_csv(f"{OUT}/matching_results.tsv", separator="\t", quote_char=None, infer_schema_length=0)
s1 = pl.read_csv(test_s1, separator="\t", quote_char=None, columns=["entity_id"], infer_schema_length=0)
missing = s1.filter(~pl.col("entity_id").is_in(mr["source1_entity_id"].implode())).height
log(f"matching_results: {mr.height} rows, cols={mr.columns}, test S1={s1.height}, missing={missing}")
del mr, s1

# candidate_pairs: official format is one row per S1 with comma-joined candidate_entity_ids
shutil.copy(src_cand, f"{OUT}/candidate_pairs.tsv")

# Official validator
test_dir = os.path.dirname(test_s1)
res = subprocess.run(["python3", validator, "--matching", f"{OUT}/matching_results.tsv",
                      "--candidate", f"{OUT}/candidate_pairs.tsv", "--test-dir", test_dir],
                     capture_output=True, text=True)
print(res.stdout, res.stderr, flush=True)
with open(f"{WORK}/validation.txt", "w") as f:
    f.write(res.stdout + res.stderr)
log("VALIDATION", "PASSED" if res.returncode == 0 else "FAILED")

# Zip both files for one browser download
with zipfile.ZipFile(f"{WORK}/submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/matching_results.tsv", "matching_results.tsv")
    z.write(f"{OUT}/candidate_pairs.tsv", "candidate_pairs.tsv")

for root, _, files in os.walk(WORK):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        log(f"  {os.path.relpath(p, WORK)}  ({os.path.getsize(p) / 1e6:.1f} MB)")
