"""
ce-probe: Inspect all parquet inputs for the cross-encoder pipeline.

Prints schemas, sample rows, row counts, candidate count distributions,
blocking recall@K of the UNION of tok+dense candidates vs ground truth,
and confirms the fold assignment + 400K S1 subsample from kb-train-v2.
Writes probe.md to /kaggle/working for easy pull.
"""

import gc
import json
import os
import sys
import time

import numpy as np
import polars as pl

WORK = "/kaggle/working"


def log(*a):
    """Timestamped logger."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# -----------------------------------------------------------------------
# 0. LOCATE FILES
# -----------------------------------------------------------------------
log("=== LOCATING INPUT FILES ===")

INPUT = "/kaggle/input"

def find_file(name):
    """Recursively find a file under /kaggle/input."""
    for root, dirs, files in os.walk(INPUT):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found under {INPUT}")


# Map of logical name -> path
FILES = {}
for fname in [
    "train_cand.parquet", "train_s1n.parquet", "train_s23n.parquet",
    "test_cand.parquet",  "test_s1n.parquet",  "test_s23n.parquet",
    "train_dense.parquet", "test_dense.parquet",
]:
    try:
        FILES[fname] = find_file(fname)
        log(f"  {fname} -> {FILES[fname]}")
    except FileNotFoundError:
        log(f"  {fname} -> NOT FOUND")

# Ground truth
GT_PATH = find_file("train_ground_truth.tsv")
log(f"  ground truth -> {GT_PATH}")

report = []  # accumulate markdown lines


def section(title):
    """Add a markdown section header to the report."""
    report.append(f"\n## {title}\n")


def table(headers, rows):
    """Add a markdown table to the report."""
    report.append("| " + " | ".join(str(h) for h in headers) + " |")
    report.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        report.append("| " + " | ".join(str(v) for v in row) + " |")


# -----------------------------------------------------------------------
# 1. SCHEMA + SAMPLE ROWS FOR EVERY PARQUET
# -----------------------------------------------------------------------
section("Parquet Schemas & Samples")

for fname, path in sorted(FILES.items()):
    log(f"\nInspecting {fname}...")
    df = pl.read_parquet(path, n_rows=5)
    schema = pl.read_parquet_schema(path)
    full_rows = pl.scan_parquet(path).select(pl.len()).collect().item()

    report.append(f"\n### {fname}")
    report.append(f"- **Path**: `{path}`")
    report.append(f"- **Rows**: {full_rows:,}")
    report.append(f"- **Columns** ({len(schema)}):")
    for col, dtype in schema.items():
        report.append(f"  - `{col}`: {dtype}")
    report.append(f"\n**Sample (5 rows)**:\n")
    report.append("```")
    report.append(str(df))
    report.append("```")
    log(f"  {fname}: {full_rows:,} rows, {len(schema)} cols")
    del df
    gc.collect()


# -----------------------------------------------------------------------
# 2. CANDIDATE ID MAPPING
# -----------------------------------------------------------------------
section("Candidate ID Mapping")

log("\nChecking how qi/ci map to entity_ids...")
s1n = pl.read_parquet(FILES["train_s1n.parquet"], columns=["entity_id"])
s23n = pl.read_parquet(FILES["train_s23n.parquet"], columns=["entity_id"])
report.append(f"- train_s1n has {len(s1n):,} rows. qi is a 0-based index into this frame.")
report.append(f"- train_s23n has {len(s23n):,} rows. ci is a 0-based index into this frame.")
report.append(f"- S1 entity IDs look like: {s1n['entity_id'][:3].to_list()}")
report.append(f"- S23 entity IDs look like: {s23n['entity_id'][:3].to_list()}")

# Check if s1n/s23n have raw text or only normalised
s1n_full = pl.read_parquet(FILES["train_s1n.parquet"], n_rows=2)
s23n_full = pl.read_parquet(FILES["train_s23n.parquet"], n_rows=2)
report.append(f"\n**train_s1n columns**: {s1n_full.columns}")
report.append(f"**train_s23n columns**: {s23n_full.columns}")

# Check for raw name/address columns
has_raw_s1 = any(c in s1n_full.columns for c in ["entity_name", "name_raw", "name"])
has_raw_s23 = any(c in s23n_full.columns for c in ["entity_name", "name_raw", "name"])
report.append(f"- S1 has raw name text: **{has_raw_s1}** (columns with 'name': {[c for c in s1n_full.columns if 'name' in c.lower()]})")
report.append(f"- S23 has raw name text: **{has_raw_s23}** (columns with 'name': {[c for c in s23n_full.columns if 'name' in c.lower()]})")

has_addr_s1 = any(c in s1n_full.columns for c in ["entity_address", "addr_raw", "address"])
has_addr_s23 = any(c in s23n_full.columns for c in ["entity_address", "addr_raw", "address"])
report.append(f"- S1 has raw address text: **{has_addr_s1}** (columns with 'addr': {[c for c in s1n_full.columns if 'addr' in c.lower()]})")
report.append(f"- S23 has raw address text: **{has_addr_s23}** (columns with 'addr': {[c for c in s23n_full.columns if 'addr' in c.lower()]})")

del s1n_full, s23n_full
gc.collect()


# -----------------------------------------------------------------------
# 3. PER-S1 CANDIDATE COUNT DISTRIBUTION (tok, dense, union)
# -----------------------------------------------------------------------
section("Candidate Count Distribution (Train)")

log("\nComputing candidate count distributions...")

# Load tok candidates
cand_tok = pl.read_parquet(FILES["train_cand.parquet"], columns=["qi", "ci"])
log(f"  tok cands: {len(cand_tok):,} pairs")

# Load dense candidates
cand_dense = pl.read_parquet(FILES["train_dense.parquet"], columns=["qi", "ci"])
log(f"  dense cands: {len(cand_dense):,} pairs")

# Union
cand_union = pl.concat([cand_tok.select("qi", "ci"), cand_dense.select("qi", "ci")]).unique()
log(f"  union cands: {len(cand_union):,} pairs")

for label, df in [("tok", cand_tok), ("dense", cand_dense), ("union", cand_union)]:
    counts = df.group_by("qi").len().rename({"len": "n"})["n"]
    desc = counts.describe()
    report.append(f"\n**{label}** per-S1 candidate counts:")
    report.append(f"  - count: {len(counts):,}")
    report.append(f"  - mean: {counts.mean():.1f}")
    report.append(f"  - median: {counts.median():.1f}")
    report.append(f"  - p90: {counts.quantile(0.9):.0f}")
    report.append(f"  - p99: {counts.quantile(0.99):.0f}")
    report.append(f"  - max: {counts.max()}")
    log(f"  {label}: mean={counts.mean():.1f}, median={counts.median():.1f}, max={counts.max()}")

del cand_tok, cand_dense
gc.collect()


# -----------------------------------------------------------------------
# 4. BLOCKING RECALL@K (UNION, ranked by best of tok/dense score)
# -----------------------------------------------------------------------
section("Blocking Recall@K (Union of tok+dense, Train)")

log("\nComputing blocking recall@K...")

# Reload with scores
cand_tok_s = pl.read_parquet(FILES["train_cand.parquet"])
cand_dense_s = pl.read_parquet(FILES["train_dense.parquet"])

# Merge: full outer join on (qi, ci)
merged = cand_tok_s.join(cand_dense_s, on=["qi", "ci"], how="full", coalesce=True)
del cand_tok_s, cand_dense_s
gc.collect()

# Identify score and rank columns
score_cols = [c for c in merged.columns if c.endswith("_score")]
rank_cols = [c for c in merged.columns if c.endswith("_rank")]
log(f"  score cols: {score_cols}")
log(f"  rank cols: {rank_cols}")

# Fill null ranks with a large number, scores with 0
for c in rank_cols:
    merged = merged.with_columns(pl.col(c).cast(pl.Float32).fill_null(999.0))
for c in score_cols:
    merged = merged.with_columns(pl.col(c).cast(pl.Float32).fill_null(0.0))

# Composite rank: minimum rank across all routes
if rank_cols:
    merged = merged.with_columns(
        pl.min_horizontal(*[pl.col(c) for c in rank_cols]).alias("best_rank")
    )
else:
    # fallback: rank by max score descending
    merged = merged.with_columns(
        pl.max_horizontal(*[pl.col(c) for c in score_cols]).alias("_best_score")
    )
    merged = merged.with_columns(
        pl.col("_best_score").rank("ordinal", descending=True).over("qi").alias("best_rank")
    )

# Load ground truth
gt = pl.read_csv(GT_PATH, separator="\t", quote_char=None,
                 schema_overrides={"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8})
gt_edges = (gt.select(
    pl.col("source1_entity_id").alias("s1"),
    pl.col("matched_entity_ids").str.split(",").alias("m"))
    .explode("m")
    .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))

log(f"  Ground truth edges: {len(gt_edges):,}")

# Map entity IDs to qi/ci indices
s1_ids = pl.read_parquet(FILES["train_s1n.parquet"], columns=["entity_id"])["entity_id"]
s23_ids = pl.read_parquet(FILES["train_s23n.parquet"], columns=["entity_id"])["entity_id"]

s1_id2qi = {eid: i for i, eid in enumerate(s1_ids.to_list())}
s23_id2ci = {eid: i for i, eid in enumerate(s23_ids.to_list())}

gt_edges = gt_edges.with_columns(
    pl.col("s1").replace_strict(s1_id2qi, default=None).cast(pl.Int64).alias("qi"),
    pl.col("m").replace_strict(s23_id2ci, default=None).cast(pl.Int64).alias("ci"),
)
gt_edges = gt_edges.filter(pl.col("qi").is_not_null() & pl.col("ci").is_not_null())
log(f"  GT edges after mapping: {len(gt_edges):,}")

# Total positive pairs in GT
n_gt = len(gt_edges)

# Recall@K
recall_rows = []
for K in [5, 10, 15, 20, "all"]:
    if K == "all":
        topk = merged.select("qi", "ci")
    else:
        topk = merged.filter(pl.col("best_rank") <= K).select("qi", "ci")

    # Join with GT to find hits
    hits = gt_edges.join(topk, on=["qi", "ci"], how="inner")
    recall = len(hits) / n_gt if n_gt > 0 else 0.0
    n_cands = len(topk)
    avg_cands = topk.group_by("qi").len()["len"].mean() if len(topk) > 0 else 0

    recall_rows.append((str(K), f"{recall:.4f}", f"{n_cands:,}", f"{avg_cands:.1f}"))
    log(f"  Recall@{K}: {recall:.4f} ({n_cands:,} pairs, avg {avg_cands:.1f} cands/S1)")

table(["K", "Recall", "Total Pairs", "Avg Cands/S1"], recall_rows)

del merged
gc.collect()


# -----------------------------------------------------------------------
# 5. CONFIRM kb-train-v2 FOLD ASSIGNMENT + 400K SUBSAMPLE
# -----------------------------------------------------------------------
section("kb-train-v2 Fold & Subsample Confirmation")

log("\nReproducing kb-train-v2 fold assignment and 400K subsample...")

# Reproduce the hash-based subsample from kb-train-v2
s1_meta = pl.read_parquet(FILES["train_s1n.parquet"], columns=["entity_id", "country"])
n_total = len(s1_meta)
MAX_S1 = 400_000
frac = MAX_S1 / n_total

keep_mask_h = (s1_meta.select(
    (pl.col("entity_id").hash(42) % 10000).alias("h"))["h"].to_numpy()
    < int(frac * 10000))
keep_qi = np.where(keep_mask_h)[0]
n_kept = len(keep_qi)

report.append(f"- Total S1: {n_total:,}")
report.append(f"- MAX_S1 = {MAX_S1:,}, frac = {frac:.6f}")
report.append(f"- After hash subsample: **{n_kept:,}** S1 entities")

# Country breakdown
kept_countries = s1_meta[keep_qi]["country"].value_counts().sort("count", descending=True)
report.append(f"- Country breakdown of subsample:")
for row in kept_countries.iter_rows(named=True):
    report.append(f"  - {row['country']}: {row['count']:,}")

# GroupKFold assignment (same as kb-train-v2)
kept_s1_ids = s1_meta["entity_id"][keep_qi].to_numpy()
log(f"  Subsample: {n_kept:,} S1, reproducing GroupKFold(5)...")

from sklearn.model_selection import GroupKFold

gkf = GroupKFold(n_splits=5)
dummy_X = np.zeros((n_kept, 1))
dummy_y = np.zeros(n_kept)
fold_ids = np.zeros(n_kept, dtype=np.int32)
for fold_i, (train_idx, val_idx) in enumerate(gkf.split(dummy_X, dummy_y, kept_s1_ids)):
    fold_ids[val_idx] = fold_i

fold_counts = {i: int((fold_ids == i).sum()) for i in range(5)}
report.append(f"\n**GroupKFold(5) fold sizes** (by S1 count):")
for fold, cnt in fold_counts.items():
    report.append(f"  - Fold {fold}: {cnt:,}")

log(f"  Fold sizes: {fold_counts}")

del s1_meta
gc.collect()


# -----------------------------------------------------------------------
# 6. TEST SIDE: quick stats
# -----------------------------------------------------------------------
section("Test Data Quick Stats")

log("\nTest side stats...")
for fname in ["test_s1n.parquet", "test_s23n.parquet", "test_cand.parquet", "test_dense.parquet"]:
    if fname in FILES:
        n = pl.scan_parquet(FILES[fname]).select(pl.len()).collect().item()
        report.append(f"- {fname}: {n:,} rows")
        log(f"  {fname}: {n:,} rows")

# Test candidate union count
if "test_cand.parquet" in FILES and "test_dense.parquet" in FILES:
    tc = pl.read_parquet(FILES["test_cand.parquet"], columns=["qi", "ci"])
    td = pl.read_parquet(FILES["test_dense.parquet"], columns=["qi", "ci"])
    tu = pl.concat([tc, td]).unique()
    report.append(f"- test union candidates: {len(tu):,} pairs")
    tu_counts = tu.group_by("qi").len()["len"]
    report.append(f"  - mean: {tu_counts.mean():.1f}, median: {tu_counts.median():.1f}, p99: {tu_counts.quantile(0.99):.0f}, max: {tu_counts.max()}")
    log(f"  test union: {len(tu):,} pairs, mean={tu_counts.mean():.1f}")
    del tc, td, tu
    gc.collect()


# -----------------------------------------------------------------------
# WRITE REPORT
# -----------------------------------------------------------------------
report_text = "\n".join(report)
with open(f"{WORK}/probe.md", "w") as f:
    f.write("# CE-Probe: Input Data Inspection\n\n" + report_text)

log(f"\n=== PROBE COMPLETE ===")
log(f"Report written to {WORK}/probe.md")

# Also save a minimal metrics.json
with open(f"{WORK}/metrics.json", "w") as f:
    json.dump({"step": "probe", "status": "complete"}, f)
