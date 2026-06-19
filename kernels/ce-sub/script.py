"""
ce-sub v2: CE-only sanity submission (optimized).

Reads ce_test.parquet from ce-infer, applies f05_decoder to produce
matching_results.tsv and candidate_pairs.tsv. Every test S1 must be present.
"""

import gc
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import subprocess
subprocess.run("pip install -q polars", shell=True)
import polars as pl

WORK = "/kaggle/working"
os.makedirs(f"{WORK}/output", exist_ok=True)

START_TIME = time.time()


def log(*a):
    """Timestamped logger."""
    elapsed = time.time() - START_TIME
    print(f"[{elapsed/60:.1f}m]", *a, flush=True)


# --- Inline f05_decoder ---

def _poisson_binomial_pmf(ps):
    """pmf[t] = P(sum of independent Bernoulli(ps) == t)."""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return pmf


def expected_f_topk(p_sorted, beta=0.5):
    """Expected F_beta of predicting top-k (k=1..n) under independence."""
    b2 = beta * beta
    n = len(p_sorted)
    ef = np.zeros(n)
    for k in range(1, n + 1):
        pa = _poisson_binomial_pmf(p_sorted[:k])
        pb = _poisson_binomial_pmf(p_sorted[k:])
        a = np.arange(k + 1)[:, None]
        b = np.arange(n - k + 1)[None, :]
        f = (1 + b2) * a / (b2 * (a + b) + k)
        ef[k - 1] = (pa[:, None] * pb[None, :] * f).sum()
    return ef


def decode(cand_ids, probs, beta=0.5, q0=None, max_k=None):
    """Return (chosen_ids, expected_score) for one S1 entity."""
    if len(cand_ids) == 0:
        return [], 1.0 if q0 is None else q0
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs)
    p = probs[order]
    ef = expected_f_topk(p, beta)
    p_empty_ind = float(np.prod(1 - p))
    if q0 is None:
        q0 = p_empty_ind
    else:
        ef = ef * (1 - q0) / max(1 - p_empty_ind, 1e-12)
    if max_k is not None:
        ef = ef[:max_k]
    k_best = int(np.argmax(ef)) + 1
    if ef[k_best - 1] <= q0:
        return [], q0
    return [cand_ids[i] for i in order[:k_best]], float(ef[k_best - 1])


def _decode_one(args):
    """Wrapper for multiprocessing: decode a single S1 entity."""
    s1, cands, probs = args
    chosen, _ = decode(cands, probs, beta=0.5)
    return (s1, ",".join(chosen) if chosen else "")


# ---------------------------------------------------------------------------
# 1. LOCATE FILES
# ---------------------------------------------------------------------------
log("=== LOCATING FILES ===")

INPUT = "/kaggle/input"


def find_file(name):
    """Recursively find a file under /kaggle/input."""
    for root, dirs, files in os.walk(INPUT):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found under {INPUT}")


CE_TEST = find_file("ce_test.parquet")
TEST_S1N = find_file("test_s1n.parquet")
log(f"CE test scores: {CE_TEST}")
log(f"Test S1: {TEST_S1N}")


# ---------------------------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------------------------
log("=== LOADING DATA ===")

scores = pl.read_parquet(CE_TEST)
log(f"CE scores: {len(scores):,} pairs, cols: {scores.columns}")

all_test_s1 = pl.read_parquet(TEST_S1N, columns=["entity_id"])["entity_id"].to_list()
all_test_s1_set = set(all_test_s1)
log(f"All test S1: {len(all_test_s1):,}")


# ---------------------------------------------------------------------------
# 3. BUILD CANDIDATE_PAIRS (one row per S1, comma-joined candidate IDs)
# ---------------------------------------------------------------------------
log("=== BUILDING CANDIDATE PAIRS ===")

cand_agg = (scores.group_by("s1_id")
            .agg(pl.col("cand_id").unique(maintain_order=True).str.join(",").alias("candidate_entity_ids")))
log(f"Candidate pairs aggregated: {len(cand_agg):,} S1 entities")


# ---------------------------------------------------------------------------
# 4. DECODE MATCHES PER S1 (parallelized)
# ---------------------------------------------------------------------------
log("=== DECODING MATCHES ===")

# Group scores by S1 — extract as lists of lists for multiprocessing
grouped = scores.group_by("s1_id").agg(
    pl.col("cand_id"),
    pl.col("ce_prob"),
)
log(f"Grouped: {len(grouped):,} S1 entities with candidates")

# Build args list using column access (faster than iter_rows)
s1_col = grouped["s1_id"].to_list()
cands_col = grouped["cand_id"].to_list()
probs_col = grouped["ce_prob"].to_list()
scored_s1_set = set(s1_col)

del grouped, scores
gc.collect()

args_list = [(s1_col[i], cands_col[i], probs_col[i]) for i in range(len(s1_col))]
del s1_col, cands_col, probs_col
gc.collect()

log(f"Decoding {len(args_list):,} S1 with multiprocessing...")

# Parallel decode using all available cores
n_workers = min(os.cpu_count() or 4, 4)
with Pool(n_workers) as pool:
    match_results = pool.map(_decode_one, args_list, chunksize=5000)

log(f"Decoded: {len(match_results):,} S1 entities")
del args_list
gc.collect()

# Add unscored S1 (predict empty)
n_unscored = 0
for s1 in all_test_s1:
    if s1 not in scored_s1_set:
        match_results.append((s1, ""))
        n_unscored += 1

log(f"Added {n_unscored:,} unscored S1 with empty predictions")
log(f"Total match rows: {len(match_results):,}")
log(f"Non-empty predictions: {sum(1 for _, m in match_results if m):,}")


# ---------------------------------------------------------------------------
# 5. WRITE OUTPUT FILES (manual to avoid polars quoting empty strings)
# ---------------------------------------------------------------------------
log("=== WRITING OUTPUT FILES ===")

# matching_results.tsv — one row per S1, tab-separated
with open(f"{WORK}/output/matching_results.tsv", "w", encoding="utf-8") as f:
    f.write("source1_entity_id\tmatched_entity_ids\n")
    for s1, matched in match_results:
        f.write(f"{s1}\t{matched}\n")
log(f"matching_results.tsv: {len(match_results):,} rows")

# candidate_pairs.tsv — one row per S1 with comma-joined candidate IDs
# Include unscored S1 with empty candidates
cand_map = dict(zip(cand_agg["s1_id"].to_list(), cand_agg["candidate_entity_ids"].to_list()))
del cand_agg
gc.collect()

with open(f"{WORK}/output/candidate_pairs.tsv", "w", encoding="utf-8") as f:
    f.write("source1_entity_id\tcandidate_entity_ids\n")
    for s1 in all_test_s1:
        cands = cand_map.get(s1, "")
        f.write(f"{s1}\t{cands}\n")
log(f"candidate_pairs.tsv: {len(all_test_s1):,} rows")
del cand_map

# Verify all test S1 present
assert len(match_results) + n_unscored >= len(all_test_s1), "Missing S1!"
log("All test S1 present: OK")


# ---------------------------------------------------------------------------
# 6. METRICS
# ---------------------------------------------------------------------------
metrics = {
    "step": "ce-sub",
    "n_test_s1": len(all_test_s1),
    "n_scored_s1": len(scored_s1_set),
    "n_unscored_s1": n_unscored,
    "n_non_empty_preds": sum(1 for _, m in match_results if m),
    "n_candidate_pairs": len(scored_s1_set) * 10,
}
with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

log(f"\n=== CE-SUB COMPLETE ===")
log(f"Scored: {len(scored_s1_set):,}, Unscored: {n_unscored:,}")

for root, dirs, files in os.walk(WORK):
    for fname in sorted(files):
        fp = os.path.join(root, fname)
        sz = os.path.getsize(fp) / 1e6
        log(f"  {os.path.relpath(fp, WORK)}  ({sz:.1f} MB)")
