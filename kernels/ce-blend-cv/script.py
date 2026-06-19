"""
ce-blend-cv: Evaluate CE + KB blended scores on fold-0 holdout.

Joins CE holdout probs (top-10 candidates) with KB OOF probs (top-30 candidates)
on (s1, candidate). Sweeps blend weight w: blended = w*ce + (1-w)*kb.
For pairs with only KB score (candidates 11-30), uses KB prob alone.
Reports per-S1 macro F0.5 for each weight.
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
INPUT = "/kaggle/input"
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


def decode(cand_ids, probs, beta=0.5):
    """Return (chosen_ids, expected_score) for one S1 entity."""
    if len(cand_ids) == 0:
        return [], 1.0
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs)
    p = probs[order]
    ef = expected_f_topk(p, beta)
    p_empty = float(np.prod(1 - p))
    if max(ef) <= p_empty:
        return [], p_empty
    k_best = int(np.argmax(ef)) + 1
    return [cand_ids[i] for i in order[:k_best]], float(ef[k_best - 1])


def f_beta(truth_set, pred_set, beta=0.5):
    """F_beta score for a single S1 entity."""
    if len(truth_set) == 0:
        return 1.0 if len(pred_set) == 0 else 0.0
    if len(pred_set) == 0:
        return 0.0
    tp = len(truth_set & pred_set)
    prec = tp / len(pred_set)
    rec = tp / len(truth_set)
    b2 = beta * beta
    if prec + rec == 0:
        return 0.0
    return (1 + b2) * prec * rec / (b2 * prec + rec)


def _decode_and_score(args):
    """Decode one S1 and compute F0.5 against ground truth."""
    s1, cands, probs, truth = args
    chosen, _ = decode(cands, probs, beta=0.5)
    return f_beta(truth, set(chosen), beta=0.5)


# ---------------------------------------------------------------------------
# 1. LOCATE AND LOAD FILES
# ---------------------------------------------------------------------------
log("=== LOADING DATA ===")


def find_file(name, root=INPUT):
    """Recursively find a file under root."""
    for dirpath, dirs, files in os.walk(root):
        if name in files:
            return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} not found under {root}")


# CE holdout predictions (fold 0)
ce_path = find_file("ce_holdout.parquet")
ce = pl.read_parquet(ce_path)
log(f"CE holdout: {len(ce):,} pairs, cols: {ce.columns}")

# KB OOF predictions (all folds)
kb_path = find_file("oof_predictions.parquet")
kb_all = pl.read_parquet(kb_path)
log(f"KB OOF (all): {len(kb_all):,} pairs, cols: {kb_all.columns}")

# Ground truth
gt_path = find_file("train_ground_truth.tsv")
gt = pl.read_csv(gt_path, separator="\t")
log(f"Ground truth: {len(gt):,} rows, cols: {gt.columns}")

# Build ground truth dict: s1 -> set of matched IDs
# matched_entity_ids is comma-separated in a single field
gt_dict = {}
for row in gt.iter_rows():
    s1, matched = row[0], row[1]
    if s1 not in gt_dict:
        gt_dict[s1] = set()
    if matched and str(matched).strip():
        gt_dict[s1].update(str(matched).split(","))
log(f"GT: {len(gt_dict):,} S1 entities with matches")
del gt
gc.collect()


# ---------------------------------------------------------------------------
# 2. FILTER KB TO FOLD-0 S1s (same S1s as CE holdout)
# ---------------------------------------------------------------------------
log("=== FILTERING KB TO FOLD-0 ===")

ce_s1_set = set(ce["s1"].unique().to_list())
log(f"CE holdout S1 count: {len(ce_s1_set):,}")

# Filter KB to only fold-0 S1 entities
kb = kb_all.filter(pl.col("s1").is_in(list(ce_s1_set)))
log(f"KB fold-0 subset: {len(kb):,} pairs")
del kb_all
gc.collect()


# ---------------------------------------------------------------------------
# 3. JOIN CE + KB ON (s1, candidate)
# ---------------------------------------------------------------------------
log("=== JOINING CE + KB ===")

# Rename columns for clarity before join
ce_renamed = ce.select([
    pl.col("s1"),
    pl.col("cand_id").alias("m"),
    pl.col("ce_prob"),
])

# Full outer join: keep all candidates from both models
joined = kb.join(ce_renamed, on=["s1", "m"], how="full", coalesce=True)
log(f"Full outer join: {len(joined):,} pairs")

# Fill missing probs with 0
joined = joined.with_columns([
    pl.col("ce_prob").fill_null(0.0),
    pl.col("p_cal").fill_null(0.0),
])

n_both = joined.filter((pl.col("ce_prob") > 0) & (pl.col("p_cal") > 0)).height
n_ce_only = joined.filter((pl.col("ce_prob") > 0) & (pl.col("p_cal") == 0)).height
n_kb_only = joined.filter((pl.col("ce_prob") == 0) & (pl.col("p_cal") > 0)).height
log(f"Both models: {n_both:,}, CE-only: {n_ce_only:,}, KB-only: {n_kb_only:,}")

del ce, ce_renamed, kb
gc.collect()


# ---------------------------------------------------------------------------
# 4. SWEEP BLEND WEIGHTS
# ---------------------------------------------------------------------------
log("=== SWEEPING BLEND WEIGHTS ===")

# Group by S1 for decoding
grouped = joined.group_by("s1").agg([
    pl.col("m"),
    pl.col("ce_prob"),
    pl.col("p_cal"),
])

s1_col = grouped["s1"].to_list()
m_col = grouped["m"].to_list()
ce_col = grouped["ce_prob"].to_list()
kb_col = grouped["p_cal"].to_list()
del grouped, joined
gc.collect()

# Pre-convert to numpy arrays for speed
ce_arrays = [np.array(x, dtype=np.float32) for x in ce_col]
kb_arrays = [np.array(x, dtype=np.float32) for x in kb_col]
del ce_col, kb_col
gc.collect()

# Build truth for these S1s
truths = [gt_dict.get(s1, set()) for s1 in s1_col]

weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
results = {}

n_workers = min(os.cpu_count() or 4, 4)

for w in weights:
    log(f"  w_ce={w:.1f} ...")

    # Blend probabilities
    def make_args(i):
        blended = w * ce_arrays[i] + (1 - w) * kb_arrays[i]
        return (s1_col[i], m_col[i], blended.tolist(), truths[i])

    args_list = [make_args(i) for i in range(len(s1_col))]

    with Pool(n_workers) as pool:
        f05_scores = pool.map(_decode_and_score, args_list, chunksize=5000)

    macro_f05 = float(np.mean(f05_scores))
    results[w] = macro_f05
    log(f"  w_ce={w:.1f} -> macro F0.5 = {macro_f05:.6f}")

del ce_arrays, kb_arrays, m_col, truths
gc.collect()


# ---------------------------------------------------------------------------
# 5. REPORT BEST
# ---------------------------------------------------------------------------
log("\n=== RESULTS ===")
best_w = max(results, key=results.get)
best_f05 = results[best_w]

for w in sorted(results):
    marker = " <-- BEST" if w == best_w else ""
    log(f"  w_ce={w:.1f}: F0.5 = {results[w]:.6f}{marker}")

log(f"\nBest blend: w_ce={best_w:.1f}, F0.5 = {best_f05:.6f}")
log(f"CE-only (w=1.0): F0.5 = {results[1.0]:.6f}")
log(f"KB-only (w=0.0): F0.5 = {results[0.0]:.6f}")
log(f"Improvement over best single: {best_f05 - max(results[0.0], results[1.0]):.6f}")


# ---------------------------------------------------------------------------
# 6. FINE-GRAINED SEARCH AROUND BEST
# ---------------------------------------------------------------------------
if 0.0 < best_w < 1.0:
    log("\n=== FINE-GRAINED SEARCH ===")
    fine_weights = np.arange(max(0.0, best_w - 0.15), min(1.0, best_w + 0.15) + 0.01, 0.05)
    fine_weights = [round(w, 2) for w in fine_weights if round(w, 1) not in [round(x, 1) for x in weights]]

    # Reload arrays
    grouped = pl.DataFrame({
        "s1": s1_col,
    })
    # Actually we already have s1_col, need to reload the prob arrays
    # Re-read since we deleted them
    ce2 = pl.read_parquet(ce_path)
    kb2 = pl.read_parquet(kb_path).filter(pl.col("s1").is_in(list(ce_s1_set)))
    ce_r = ce2.select([pl.col("s1"), pl.col("cand_id").alias("m"), pl.col("ce_prob")])
    joined2 = kb2.join(ce_r, on=["s1", "m"], how="full", coalesce=True).with_columns([
        pl.col("ce_prob").fill_null(0.0),
        pl.col("p_cal").fill_null(0.0),
    ])
    grouped2 = joined2.group_by("s1").agg([pl.col("m"), pl.col("ce_prob"), pl.col("p_cal")])
    s1_col2 = grouped2["s1"].to_list()
    m_col2 = grouped2["m"].to_list()
    ce_a2 = [np.array(x, dtype=np.float32) for x in grouped2["ce_prob"].to_list()]
    kb_a2 = [np.array(x, dtype=np.float32) for x in grouped2["p_cal"].to_list()]
    truths2 = [gt_dict.get(s1, set()) for s1 in s1_col2]
    del ce2, kb2, ce_r, joined2, grouped2
    gc.collect()

    for w in fine_weights:
        if w in results:
            continue
        log(f"  w_ce={w:.2f} ...")
        args_list = [(s1_col2[i], m_col2[i], (w * ce_a2[i] + (1 - w) * kb_a2[i]).tolist(), truths2[i])
                     for i in range(len(s1_col2))]
        with Pool(n_workers) as pool:
            f05_scores = pool.map(_decode_and_score, args_list, chunksize=5000)
        macro_f05 = float(np.mean(f05_scores))
        results[w] = macro_f05
        log(f"  w_ce={w:.2f} -> macro F0.5 = {macro_f05:.6f}")

    best_w = max(results, key=results.get)
    best_f05 = results[best_w]
    log(f"\nFinal best: w_ce={best_w}, F0.5 = {best_f05:.6f}")


# ---------------------------------------------------------------------------
# 7. METRICS
# ---------------------------------------------------------------------------
metrics = {
    "step": "ce-blend-cv",
    "holdout_fold": 0,
    "n_s1_evaluated": len(s1_col),
    "best_w_ce": best_w,
    "best_f05": best_f05,
    "ce_only_f05": results[1.0],
    "kb_only_f05": results[0.0],
    "all_results": {str(k): v for k, v in sorted(results.items())},
}
with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

log("\n=== CE-BLEND-CV COMPLETE ===")
