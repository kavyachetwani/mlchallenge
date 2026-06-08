"""
pb-feat-train: Feature engineering for train candidate pairs.
Computes ~60 features per (S1, candidate) pair across all normalised variants.
"""
import os
import sys
import json
import time
import gc
import re
from collections import defaultdict
from math import log

os.system("pip install -q polars rapidfuzz")

import polars as pl
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein, JaroWinkler

START = time.time()
OUT = "/kaggle/working"
NORM_DIR = "/kaggle/input/pb-norm-train"
BLOCK_DIR = "/kaggle/input/pb-block-train"
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)


# ============================================================
# Feature computation functions
# ============================================================

def safe_ratio(a, b):
    """Safe division returning 0 on zero denominator."""
    return a / b if b > 0 else 0.0


def compute_idf(texts):
    """Compute IDF weights from a corpus of texts (unsupervised)."""
    doc_freq = defaultdict(int)
    n_docs = len(texts)
    for t in texts:
        if t:
            for token in set(t.split()):
                doc_freq[token] += 1
    idf = {}
    for token, df in doc_freq.items():
        idf[token] = log(n_docs / (df + 1))
    return idf


def idf_weighted_overlap(tokens1, tokens2, idf):
    """IDF-weighted token overlap between two token sets."""
    if not tokens1 or not tokens2:
        return 0.0, 0.0, 0.0
    s1 = set(tokens1.split()) if isinstance(tokens1, str) else tokens1
    s2 = set(tokens2.split()) if isinstance(tokens2, str) else tokens2

    overlap = s1 & s2
    if not overlap:
        return 0.0, 0.0, 0.0

    total_idf = sum(idf.get(t, 0) for t in overlap)

    # Median IDF for rare/common split
    all_idfs = sorted([idf.get(t, 0) for t in (s1 | s2)])
    median_idf = all_idfs[len(all_idfs) // 2] if all_idfs else 0

    rare_overlap = sum(1 for t in overlap if idf.get(t, 0) > median_idf)
    common_overlap = sum(1 for t in overlap if idf.get(t, 0) <= median_idf)

    return total_idf, rare_overlap, common_overlap


def compute_pair_features(s1_row, cand_row, idf):
    """Compute all features for one (S1, candidate) pair."""
    feats = {}

    # --- String similarities across variants ---
    for variant in ["name_raw", "name_norm", "name_sorted"]:
        s1_val = s1_row.get(variant, "") or ""
        c_val = cand_row.get(variant, "") or ""

        feats[f"{variant}_levenshtein"] = Levenshtein.normalized_similarity(s1_val, c_val)
        feats[f"{variant}_jaro_winkler"] = JaroWinkler.similarity(s1_val, c_val)
        feats[f"{variant}_token_set_ratio"] = fuzz.token_set_ratio(s1_val, c_val) / 100.0
        feats[f"{variant}_partial_ratio"] = fuzz.partial_ratio(s1_val, c_val) / 100.0

    for variant in ["addr_norm", "addr_sorted"]:
        s1_val = s1_row.get(variant, "") or ""
        c_val = cand_row.get(variant, "") or ""

        feats[f"{variant}_levenshtein"] = Levenshtein.normalized_similarity(s1_val, c_val)
        feats[f"{variant}_jaro_winkler"] = JaroWinkler.similarity(s1_val, c_val)
        feats[f"{variant}_token_set_ratio"] = fuzz.token_set_ratio(s1_val, c_val) / 100.0

    # Combined name+addr
    s1_combined = f"{s1_row.get('name_norm', '')} {s1_row.get('addr_norm', '')}".strip()
    c_combined = f"{cand_row.get('name_norm', '')} {cand_row.get('addr_norm', '')}".strip()
    feats["combined_levenshtein"] = Levenshtein.normalized_similarity(s1_combined, c_combined)
    feats["combined_token_set_ratio"] = fuzz.token_set_ratio(s1_combined, c_combined) / 100.0

    # --- Exact matches + missing flags ---
    s1_pc = s1_row.get("postal_code", "") or ""
    c_pc = cand_row.get("postal_code", "") or ""
    feats["postal_code_equal"] = float(s1_pc == c_pc and s1_pc != "")
    feats["postal_code_prefix3"] = float(s1_pc[:3] == c_pc[:3] and len(s1_pc) >= 3 and len(c_pc) >= 3)
    feats["postal_code_missing"] = float(s1_pc == "" or c_pc == "")

    s1_hn = s1_row.get("house_number", "") or ""
    c_hn = cand_row.get("house_number", "") or ""
    feats["house_number_equal"] = float(s1_hn == c_hn and s1_hn != "")
    feats["house_number_missing"] = float(s1_hn == "" or c_hn == "")

    s1_ct = s1_row.get("city_token", "") or ""
    c_ct = cand_row.get("city_token", "") or ""
    feats["city_equal"] = float(s1_ct == c_ct and s1_ct != "")

    s1_lf = s1_row.get("legal_form", "") or ""
    c_lf = cand_row.get("legal_form", "") or ""
    feats["legal_form_equal"] = float(s1_lf == c_lf and s1_lf != "")
    feats["legal_form_both_missing"] = float(s1_lf == "" and c_lf == "")

    # --- Token-level IDF features ---
    s1_name = s1_row.get("name_norm", "") or ""
    c_name = cand_row.get("name_norm", "") or ""
    total_idf, rare_ov, common_ov = idf_weighted_overlap(s1_name, c_name, idf)
    feats["idf_overlap"] = total_idf
    feats["rare_token_overlap"] = rare_ov
    feats["common_token_overlap"] = common_ov

    # Token containment ratio
    s1_toks = set(s1_name.split()) if s1_name else set()
    c_toks = set(c_name.split()) if c_name else set()
    inter = len(s1_toks & c_toks)
    feats["token_containment_s1"] = safe_ratio(inter, len(s1_toks))
    feats["token_containment_cand"] = safe_ratio(inter, len(c_toks))

    # --- Length ratios ---
    feats["name_length_ratio"] = safe_ratio(min(len(s1_name), len(c_name)), max(len(s1_name), len(c_name)))
    s1_addr = s1_row.get("addr_norm", "") or ""
    c_addr = cand_row.get("addr_norm", "") or ""
    feats["addr_length_ratio"] = safe_ratio(min(len(s1_addr), len(c_addr)), max(len(s1_addr), len(c_addr)))
    feats["total_char_ratio"] = safe_ratio(
        min(len(s1_combined), len(c_combined)),
        max(len(s1_combined), len(c_combined))
    )

    return feats


def add_per_s1_aggregates(features_df):
    """Add per-S1 aggregate features (critical for winning)."""
    # Use name_norm_levenshtein as the primary score for aggregates
    score_col = "name_norm_levenshtein"
    if score_col not in features_df.columns:
        return features_df

    # Per-S1 aggregates
    aggs = features_df.group_by("s1_id").agg([
        pl.col(score_col).max().alias("s1_max_score"),
        pl.col(score_col).mean().alias("s1_mean_score"),
        pl.col(score_col).std().alias("s1_std_score"),
        pl.col(score_col).min().alias("s1_min_score"),
        pl.len().alias("s1_num_candidates"),
        (pl.col(score_col) > 0.5).sum().alias("s1_n_above_05"),
        (pl.col(score_col) > 0.3).sum().alias("s1_n_above_03"),
    ])

    features_df = features_df.join(aggs, on="s1_id", how="left")

    # Rank and relative scores
    features_df = features_df.with_columns([
        pl.col(score_col).rank("dense", descending=True).over("s1_id").alias("rank_among_candidates"),
    ])

    features_df = features_df.with_columns([
        (pl.col(score_col) - pl.col("s1_max_score")).alias("score_minus_best"),
        (pl.col(score_col) / pl.col("s1_max_score").clip(lower_bound=0.001)).alias("score_ratio_to_best"),
    ])

    # Score minus second best
    # Get second-best per S1
    second_best = features_df.filter(pl.col("rank_among_candidates") == 2).select(
        "s1_id", pl.col(score_col).alias("s1_second_best")
    )
    features_df = features_df.join(second_best, on="s1_id", how="left")
    features_df = features_df.with_columns([
        (pl.col(score_col) - pl.col("s1_second_best").fill_null(0)).alias("score_minus_second"),
    ])

    return features_df


# ============================================================
# Main
# ============================================================

# Find candidate files
cand_files = [f for f in os.listdir(BLOCK_DIR) if f.startswith("candidates_train_") and f.endswith(".parquet")]
print(f"Found candidate files: {sorted(cand_files)}")

# Find normalised files
norm_files = [f for f in os.listdir(NORM_DIR) if f.startswith("norm_train_") and f.endswith(".parquet")]
print(f"Found normalised files: {sorted(norm_files)}")

# Parse countries from candidate files
countries = []
for f in cand_files:
    country = f.replace("candidates_train_", "").replace(".parquet", "")
    countries.append(country)

print(f"Countries to process: {countries}")

all_metrics = {}

for country in sorted(countries):
    print(f"\n{'='*60}")
    print(f"FEATURES: country={country}")

    feat_path = f"{OUT}/features_train_{country}.parquet"
    if os.path.exists(feat_path):
        print(f"  Already done, skipping")
        continue

    # Load candidates
    cands = pl.read_parquet(os.path.join(BLOCK_DIR, f"candidates_train_{country}.parquet"))
    print(f"  Candidates: {len(cands)} pairs")

    # Load normalised S1
    s1_file = f"norm_train_source1_{country}.parquet"
    if not os.path.exists(os.path.join(NORM_DIR, s1_file)):
        print(f"  S1 file not found: {s1_file}, skipping")
        continue
    s1 = pl.read_parquet(os.path.join(NORM_DIR, s1_file))
    s1_id_col = [c for c in s1.columns if "entity_id" in c.lower() or "id" in c.lower()][0]
    print(f"  S1: {len(s1)} rows, ID: {s1_id_col}")

    # Load normalised pool (S2 + S3)
    pool_dfs = []
    for src in ["source2", "source3"]:
        sf = f"norm_train_{src}_{country}.parquet"
        if os.path.exists(os.path.join(NORM_DIR, sf)):
            pool_dfs.append(pl.read_parquet(os.path.join(NORM_DIR, sf)))
    pool = pl.concat(pool_dfs)
    pool_id_col = [c for c in pool.columns if "entity_id" in c.lower() or "id" in c.lower()][0]
    print(f"  Pool: {len(pool)} rows, ID: {pool_id_col}")
    del pool_dfs
    gc.collect()

    # Build lookup dicts for fast access
    s1_dict = {}
    cols_to_keep = ["name_raw", "name_norm", "name_sorted", "legal_form",
                    "addr_norm", "addr_sorted", "postal_code", "house_number", "city_token"]
    for row in s1.iter_rows(named=True):
        s1_dict[row[s1_id_col]] = {c: row.get(c, "") for c in cols_to_keep}

    pool_dict = {}
    for row in pool.iter_rows(named=True):
        pool_dict[row[pool_id_col]] = {c: row.get(c, "") for c in cols_to_keep}

    # Compute IDF on pool names (unsupervised)
    pool_names = pool["name_norm"].to_list()
    idf = compute_idf(pool_names)
    print(f"  IDF vocabulary: {len(idf)} tokens")

    del s1, pool
    gc.collect()

    # Compute features for each candidate pair
    t0 = time.time()
    feature_rows = []
    cand_s1_ids = cands["s1_id"].to_list()
    cand_ids = cands["cand_id"].to_list()

    # Include blocking route info
    has_routes = "route_bitmask" in cands.columns
    route_bitmasks = cands["route_bitmask"].to_list() if has_routes else [0] * len(cands)
    score_jaccards = cands["score_jaccard"].to_list() if "score_jaccard" in cands.columns else [0] * len(cands)
    score_bm25s = cands["score_bm25"].to_list() if "score_bm25" in cands.columns else [0] * len(cands)
    score_exacts = cands["score_exact"].to_list() if "score_exact" in cands.columns else [0] * len(cands)

    for idx in range(len(cand_s1_ids)):
        s1_id = cand_s1_ids[idx]
        cand_id = cand_ids[idx]

        s1_row = s1_dict.get(s1_id)
        cand_row = pool_dict.get(cand_id)

        if s1_row is None or cand_row is None:
            continue

        feats = compute_pair_features(s1_row, cand_row, idf)
        feats["s1_id"] = s1_id
        feats["cand_id"] = cand_id

        # Blocking meta features
        feats["route_count"] = bin(route_bitmasks[idx]).count("1")
        feats["blocking_score_jaccard"] = score_jaccards[idx]
        feats["blocking_score_bm25"] = score_bm25s[idx]
        feats["blocking_score_exact"] = score_exacts[idx]

        feature_rows.append(feats)

        if (idx + 1) % 50000 == 0:
            print(f"  Computed {idx+1}/{len(cand_s1_ids)} features ({time.time()-t0:.0f}s)")

    print(f"  Feature computation: {len(feature_rows)} rows in {time.time()-t0:.0f}s")

    # Build DataFrame
    features_df = pl.DataFrame(feature_rows)

    # Add labels from ground truth
    gt_path = os.path.join(NORM_DIR, "train_ground_truth.parquet")
    gt = pl.read_parquet(gt_path)
    gt_s1_col = gt.columns[0]
    gt_match_col = gt.columns[1]

    # Create label column
    gt_pairs = set(zip(gt[gt_s1_col].to_list(), gt[gt_match_col].to_list()))
    labels = []
    for row in feature_rows:
        label = 1 if (row["s1_id"], row["cand_id"]) in gt_pairs else 0
        labels.append(label)

    features_df = features_df.with_columns(pl.Series("label", labels))

    # Add per-S1 aggregates
    features_df = add_per_s1_aggregates(features_df)

    # Save
    features_df.write_parquet(feat_path)
    size_mb = os.path.getsize(feat_path) / 1e6

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    print(f"  Saved {feat_path}: {len(features_df)} rows, {size_mb:.1f} MB")
    print(f"  Labels: {n_pos} positive, {n_neg} negative ({100*n_pos/max(len(labels),1):.1f}% pos)")
    print(f"  Columns ({len(features_df.columns)}): {features_df.columns[:10]}...")

    all_metrics[country] = {
        "n_pairs": len(features_df),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "pos_rate": round(n_pos / max(len(labels), 1), 4),
        "n_features": len(features_df.columns) - 3,  # exclude s1_id, cand_id, label
        "size_mb": round(size_mb, 1),
    }

    del features_df, feature_rows, s1_dict, pool_dict, cands, idf, labels
    gc.collect()

# Save metrics
total_elapsed = time.time() - START
all_metrics["runtime_seconds"] = round(total_elapsed, 1)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)

print(f"\nAll features done in {total_elapsed:.0f}s")
print(json.dumps(all_metrics, indent=2, default=str))

print("\nOutput files:")
for f in sorted(os.listdir(OUT)):
    if f.endswith('.parquet'):
        size_mb = os.path.getsize(f"{OUT}/{f}") / 1e6
        print(f"  {f}: {size_mb:.1f} MB")
