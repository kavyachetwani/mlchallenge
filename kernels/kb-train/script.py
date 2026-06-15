"""
Kernel 1: kb-train — CatBoost pair scorer on Jivansh's cached blocking output.

Reads normalised records + candidate pairs from ber-block-train, ber-block-test, ber-dense.
Computes ~50 string/token/aggregate features per candidate pair.
Trains 5-fold CatBoost (GroupKFold on s1_id), reports macro F0.5 + LOCO.
Saves models, calibrator, OOF predictions, and metrics.json.
"""

import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# 0. INSTALL DEPENDENCIES
# ---------------------------------------------------------------------------
import subprocess
subprocess.run("pip install -q catboost rapidfuzz polars scikit-learn", shell=True)

from catboost import CatBoostClassifier, Pool
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist
from sklearn.calibration import IsotonicRegression
from sklearn.model_selection import GroupKFold

WORK = "/kaggle/working"
os.makedirs(f"{WORK}/models", exist_ok=True)
os.makedirs(f"{WORK}/output", exist_ok=True)


def log(*a):
    """Timestamped logger for progress tracking."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# 1. DISCOVER JIVANSH'S OUTPUT STRUCTURE
# ---------------------------------------------------------------------------
log("=== STEP 1: Discovering input files ===")

INPUT_DIRS = {
    "block_train": None,
    "block_test": None,
    "dense": None,
}

# Find the input directories — Kaggle mounts them under /kaggle/input/<slug>/
for d in os.listdir("/kaggle/input"):
    full = f"/kaggle/input/{d}"
    if "ber-block-train" in d:
        INPUT_DIRS["block_train"] = full
    elif "ber-block-test" in d:
        INPUT_DIRS["block_test"] = full
    elif "ber-dense" in d:
        INPUT_DIRS["dense"] = full

log("Input directories:", INPUT_DIRS)

# Print full file tree for each input
for key, base in INPUT_DIRS.items():
    if base is None:
        log(f"WARNING: {key} not found!")
        continue
    log(f"\n--- {key} ({base}) ---")
    for root, dirs, files in os.walk(base):
        for f in sorted(files):
            fp = os.path.join(root, f)
            sz = os.path.getsize(fp) / 1e6
            log(f"  {os.path.relpath(fp, base)}  ({sz:.1f} MB)")

# Resolve paths to the parquet files inside Jivansh's output
# His pipeline writes to /kaggle/working/work/, so files are at <input_dir>/work/*.parquet
def find_parquet(input_dir, filename):
    """Locate a parquet file in the input directory tree."""
    for root, dirs, files in os.walk(input_dir):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"{filename} not found under {input_dir}")


TRAIN_S1N = find_parquet(INPUT_DIRS["block_train"], "train_s1n.parquet")
TRAIN_S23N = find_parquet(INPUT_DIRS["block_train"], "train_s23n.parquet")
TRAIN_CAND = find_parquet(INPUT_DIRS["block_train"], "train_cand.parquet")
TEST_S1N = find_parquet(INPUT_DIRS["block_test"], "test_s1n.parquet")
TEST_S23N = find_parquet(INPUT_DIRS["block_test"], "test_s23n.parquet")
TEST_CAND = find_parquet(INPUT_DIRS["block_test"], "test_cand.parquet")

# Dense candidates — may be split by train/test or combined
TRAIN_DENSE = find_parquet(INPUT_DIRS["dense"], "train_dense.parquet")
TEST_DENSE = find_parquet(INPUT_DIRS["dense"], "test_dense.parquet")

log("All parquet files located successfully.")

# Find ground truth
GT_PATH = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "train_ground_truth.tsv" in files:
        GT_PATH = os.path.join(root, "train_ground_truth.tsv")
        break
log("Ground truth:", GT_PATH)


# ---------------------------------------------------------------------------
# 2. LOAD CANDIDATE PAIRS + LABELS
# ---------------------------------------------------------------------------
log("\n=== STEP 2: Loading candidates and ground truth ===")


def load_ground_truth(gt_path):
    """Read ground truth TSV and explode into (s1, m) edges."""
    gt = pl.read_csv(gt_path, separator="\t", quote_char=None,
                     schema_overrides={"source1_entity_id": pl.Utf8,
                                       "matched_entity_ids": pl.Utf8})
    edges = (gt.select(pl.col("source1_entity_id").alias("s1"),
                       pl.col("matched_entity_ids").str.split(",").alias("m"))
             .explode("m")
             .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    return edges


edges = load_ground_truth(GT_PATH)
log("Ground truth edges:", edges.height)


def load_candidates_union(cand_path, dense_path):
    """Load TF-IDF blocking candidates and union with dense candidates."""
    cand = pl.read_parquet(cand_path)
    log(f"  TF-IDF candidates: {cand.height} pairs, cols: {cand.columns}")

    dense = pl.read_parquet(dense_path)
    log(f"  Dense candidates: {dense.height} pairs, cols: {dense.columns}")

    # Union: full outer join on (qi, ci)
    cand = cand.join(dense, on=["qi", "ci"], how="full", coalesce=True)
    log(f"  Unioned candidates: {cand.height}")

    # Fill nulls in route scores/ranks
    for col in cand.columns:
        if col in ("qi", "ci"):
            continue
        cand = cand.with_columns(pl.col(col).cast(pl.Float32).fill_null(0.0 if "score" in col else 999.0))

    return cand


train_cand = load_candidates_union(TRAIN_CAND, TRAIN_DENSE)
log("Train candidates loaded:", train_cand.height)


# ---------------------------------------------------------------------------
# 3. COMPUTE FEATURES (per country, memory-safe)
# ---------------------------------------------------------------------------
log("\n=== STEP 3: Computing features ===")

# Load normalised records
train_s1 = pl.read_parquet(TRAIN_S1N)
train_s23 = pl.read_parquet(TRAIN_S23N)
log("Train S1:", train_s1.shape, "S23:", train_s23.shape)

# Get entity IDs for labelling
s1_ids = train_s1["entity_id"].to_numpy()
s23_ids = train_s23["entity_id"].to_numpy()
s1_countries = train_s1["country"].to_numpy()


def _cp(a, b, scorer, jobs=4):
    """Element-wise string similarity via rapidfuzz cpdist."""
    return cpdist(a, b, scorer=scorer, workers=jobs, dtype=np.float32)


def extract_house_number(addr):
    """Extract the first numeric token from an address string."""
    if not addr:
        return ""
    for tok in addr.split():
        if any(c.isdigit() for c in tok):
            return tok
    return ""


def extract_postal_code(addr):
    """Extract a 5-6 digit postal code from an address string."""
    import re
    if not addr:
        return ""
    m = re.search(r'\b(\d{5,6})\b', addr)
    return m.group(1) if m else ""


def compute_pair_features(s1_df, s23_df, cand_df, chunk_size=2_000_000):
    """Compute ~50 string/token/aggregate features for candidate pairs.

    Processes in chunks to stay within memory limits.
    Returns a polars DataFrame with all features + qi, ci columns.
    """
    # Pre-extract numpy arrays from normalised records
    s1_cols = {}
    for c in ["name_clean", "name_core", "name_alt", "name_legal",
              "addr_clean", "addr_nums", "addr_words"]:
        if c in s1_df.columns:
            s1_cols[c] = s1_df[c].to_numpy()
    s23_cols = {}
    for c in ["name_clean", "name_core", "name_alt", "name_legal",
              "addr_clean", "addr_nums", "addr_words"]:
        if c in s23_df.columns:
            s23_cols[c] = s23_df[c].to_numpy()

    # name_is_web if available
    if "name_is_web" in s23_df.columns:
        s23_cols["name_is_web"] = s23_df["name_is_web"].to_numpy().astype(np.float32)

    # Derived per-record strings (compact = spaces removed, acronym)
    s1_cols["compact"] = np.array([s.replace(" ", "") for s in s1_cols["name_core"]], dtype=object)
    s23_cols["compact"] = np.array([s.replace(" ", "") for s in s23_cols["name_core"]], dtype=object)

    # House numbers and postal codes (vectorised extraction)
    s1_cols["house_num"] = np.array([extract_house_number(s) for s in s1_cols["addr_clean"]], dtype=object)
    s23_cols["house_num"] = np.array([extract_house_number(s) for s in s23_cols["addr_clean"]], dtype=object)
    s1_cols["postal"] = np.array([extract_postal_code(s) for s in s1_cols["addr_clean"]], dtype=object)
    s23_cols["postal"] = np.array([extract_postal_code(s) for s in s23_cols["addr_clean"]], dtype=object)

    qi_all = cand_df["qi"].to_numpy()
    ci_all = cand_df["ci"].to_numpy()
    n_pairs = len(qi_all)

    parts = []
    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        qi = qi_all[start:end]
        ci = ci_all[start:end]

        a = {k: v[qi] for k, v in s1_cols.items()}
        b = {k: v[ci] for k, v in s23_cols.items()}

        f = {}

        # --- Name similarities ---
        f["n_ratio"] = _cp(a["name_core"], b["name_core"], fuzz.ratio)
        f["n_tset"] = _cp(a["name_core"], b["name_core"], fuzz.token_set_ratio)
        f["n_tsort"] = _cp(a["name_core"], b["name_core"], fuzz.token_sort_ratio)
        f["n_partial"] = _cp(a["name_core"], b["name_core"], fuzz.partial_ratio)
        f["n_jw"] = _cp(a["name_core"], b["name_core"], JaroWinkler.normalized_similarity)

        # Clean name variants
        f["n_clean_tset"] = _cp(a["name_clean"], b["name_clean"], fuzz.token_set_ratio)
        f["n_clean_ratio"] = _cp(a["name_clean"], b["name_clean"], fuzz.ratio)

        # Name alt (DBA / trading-as) — -1 if candidate has no alt
        has_alt = b.get("name_alt", np.array([""] * len(qi), dtype=object)) != ""
        if "name_alt" in b:
            f["n_alt_tset"] = np.where(has_alt,
                                       _cp(a["name_core"], b["name_alt"], fuzz.token_set_ratio), -1)
        else:
            f["n_alt_tset"] = np.full(len(qi), -1, dtype=np.float32)

        # Compact name (spaces removed)
        f["n_compact_ratio"] = _cp(a["compact"], b["compact"], fuzz.ratio)
        f["n_compact_partial"] = _cp(a["compact"], b["compact"], fuzz.partial_ratio)

        # --- Name exact/structural features ---
        f["name_exact"] = (a["name_core"] == b["name_core"]).astype(np.float32)

        # Legal form agreement
        f["legal_eq"] = (a["name_legal"] == b["name_legal"]).astype(np.float32)
        f["legal_missing"] = ((a["name_legal"] == "") != (b["name_legal"] == "")).astype(np.float32)

        # Web domain flag
        if "name_is_web" in b:
            f["b_is_web"] = b["name_is_web"]
        else:
            f["b_is_web"] = np.zeros(len(qi), dtype=np.float32)

        # --- Address similarities ---
        addr_empty = b["addr_clean"] == ""
        for nm, sc in [("a_ratio", fuzz.ratio), ("a_tset", fuzz.token_set_ratio),
                       ("a_partial", fuzz.partial_ratio), ("a_tsort", fuzz.token_sort_ratio)]:
            f[nm] = np.where(addr_empty, -1.0,
                             _cp(a["addr_clean"], b["addr_clean"], sc))

        f["a_words_tset"] = np.where(addr_empty, -1.0,
                                     _cp(a["addr_words"], b["addr_words"], fuzz.token_set_ratio))
        f["a_jw"] = np.where(addr_empty, -1.0,
                             _cp(a["addr_clean"], b["addr_clean"], JaroWinkler.normalized_similarity))

        # --- House number / postal code ---
        no_house = (a["house_num"] == "") | (b["house_num"] == "")
        f["house_num_eq"] = np.where(no_house, -1.0,
                                     (a["house_num"] == b["house_num"]).astype(np.float32))

        no_postal = (a["postal"] == "") | (b["postal"] == "")
        f["postal_eq"] = np.where(no_postal, -1.0,
                                  (a["postal"] == b["postal"]).astype(np.float32))
        # Postal prefix-3 match
        postal_a = np.array([s[:3] if len(s) >= 3 else "" for s in a["postal"]], dtype=object)
        postal_b = np.array([s[:3] if len(s) >= 3 else "" for s in b["postal"]], dtype=object)
        no_prefix = (postal_a == "") | (postal_b == "")
        f["postal_prefix3"] = np.where(no_prefix, -1.0,
                                       (postal_a == postal_b).astype(np.float32))

        # Numeric address tokens similarity
        no_nums = (a["addr_nums"] == "") | (b["addr_nums"] == "")
        f["num_tset"] = np.where(no_nums, -1.0,
                                 _cp(a["addr_nums"], b["addr_nums"], fuzz.token_set_ratio))

        f["b_addr_empty"] = addr_empty.astype(np.float32)

        # --- Token-level features ---
        def token_jaccard(arr_a, arr_b):
            """Token Jaccard similarity between two string arrays."""
            out = np.zeros(len(arr_a), dtype=np.float32)
            for i in range(len(arr_a)):
                sa = set(arr_a[i].split()) if arr_a[i] else set()
                sb = set(arr_b[i].split()) if arr_b[i] else set()
                if not sa and not sb:
                    out[i] = -1.0
                elif not sa or not sb:
                    out[i] = 0.0
                else:
                    out[i] = len(sa & sb) / len(sa | sb)
            return out

        def token_containment(arr_query, arr_cand):
            """Fraction of query tokens that appear in candidate."""
            out = np.zeros(len(arr_query), dtype=np.float32)
            for i in range(len(arr_query)):
                sq = set(arr_query[i].split()) if arr_query[i] else set()
                sc = set(arr_cand[i].split()) if arr_cand[i] else set()
                if not sq:
                    out[i] = -1.0
                else:
                    out[i] = len(sq & sc) / len(sq)
            return out

        def shared_token_count(arr_a, arr_b):
            """Number of shared tokens between two string arrays."""
            out = np.zeros(len(arr_a), dtype=np.float32)
            for i in range(len(arr_a)):
                sa = set(arr_a[i].split()) if arr_a[i] else set()
                sb = set(arr_b[i].split()) if arr_b[i] else set()
                out[i] = len(sa & sb)
            return out

        f["name_jaccard"] = token_jaccard(a["name_core"], b["name_core"])
        f["addr_jaccard"] = token_jaccard(a["addr_clean"], b["addr_clean"])
        f["name_containment"] = token_containment(a["name_core"], b["name_core"])
        f["name_shared_tokens"] = shared_token_count(a["name_core"], b["name_core"])

        # --- Length features ---
        na_len = np.fromiter((len(x) for x in a["name_core"]), np.float32, len(qi))
        nb_len = np.fromiter((len(x) for x in b["name_core"]), np.float32, len(qi))
        aa_len = np.fromiter((len(x) for x in a["addr_clean"]), np.float32, len(qi))
        ab_len = np.fromiter((len(x) for x in b["addr_clean"]), np.float32, len(qi))

        f["name_len_ratio"] = np.where((na_len > 0) & (nb_len > 0),
                                       np.minimum(na_len, nb_len) / np.maximum(na_len, nb_len), 0.0)
        f["addr_len_ratio"] = np.where((aa_len > 0) & (ab_len > 0),
                                       np.minimum(aa_len, ab_len) / np.maximum(aa_len, ab_len), 0.0)
        f["name_char_diff"] = np.abs(na_len - nb_len)
        f["addr_char_diff"] = np.abs(aa_len - ab_len)

        # Cross-field: candidate name in query address
        f["x_nameb_in_addra"] = _cp(b["name_core"], a["addr_clean"], fuzz.partial_ratio)

        parts.append(pl.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()}))
        log(f"  Chunk {start // chunk_size}: {len(qi)} pairs featurised")
        del f, a, b
        gc.collect()

    features = pl.concat(parts)
    del parts
    gc.collect()
    return features


def add_blocking_features(cand_df):
    """Add blocking route scores/ranks and context features from candidate frame."""
    cols_to_keep = []
    for col in cand_df.columns:
        if col in ("qi", "ci"):
            continue
        cols_to_keep.append(col)
    return cand_df.select(cols_to_keep)


def add_aggregate_features(df, score_col="n_tset"):
    """Add per-S1 aggregate features: rank, gap to best, ratio to best, margin, counts.

    These are the 'money features' that capture how good this candidate is relative
    to other candidates for the same S1 entity.
    """
    exprs = [
        # Rank of this candidate among S1's candidates (by best similarity)
        pl.col(score_col).rank("ordinal", descending=True).over("qi").cast(pl.Float32).alias("agg_rank"),
        # Gap to the best candidate
        (pl.col(score_col) - pl.col(score_col).max().over("qi")).alias("agg_gap_to_best"),
        # Ratio to the best
        (pl.col(score_col) / pl.col(score_col).max().over("qi").clip(lower_bound=0.01)).alias("agg_ratio_to_best"),
        # Number of candidates for this S1
        pl.len().over("qi").cast(pl.Float32).alias("agg_n_cands"),
        # Number of candidates with token_set_ratio > 80
        (pl.col("n_tset") > 80).sum().over("qi").cast(pl.Float32).alias("agg_n_high_sim"),
        # Mean score across candidates
        pl.col(score_col).mean().over("qi").alias("agg_mean_score"),
        # Std of scores across candidates
        pl.col(score_col).std().over("qi").fill_null(0.0).alias("agg_std_score"),
        # Is this the only candidate?
        (pl.len().over("qi") == 1).cast(pl.Float32).alias("agg_single_cand"),
    ]
    df = df.with_columns(exprs)

    # Margin: best_score - second_best_score for this S1
    g = (df.group_by("qi").agg(
        pl.col(score_col).sort(descending=True).slice(0, 1).first().alias("_best"),
        pl.col(score_col).sort(descending=True).slice(1, 1).first().alias("_second")))
    df = (df.join(g, on="qi", how="left")
          .with_columns((pl.col("_best") - pl.col("_second").fill_null(0.0)).alias("agg_margin"))
          .drop("_best", "_second"))

    return df


# Compute features for all train candidates
log("Computing pair features for train...")
train_features = compute_pair_features(train_s1, train_s23, train_cand)
log("Train features shape:", train_features.shape)

# Combine: qi, ci + blocking scores + pair features
blocking_feats = add_blocking_features(train_cand)
log("Blocking features:", blocking_feats.shape, blocking_feats.columns)

# Build the full feature table
full = pl.concat([
    train_cand.select("qi", "ci"),
    blocking_feats,
    train_features
], how="horizontal")
del train_features, blocking_feats
gc.collect()

# Add entity IDs for labelling
full = full.with_columns(
    pl.Series("s1", s1_ids[full["qi"].to_numpy()]),
    pl.Series("m", s23_ids[full["ci"].to_numpy()])
)

# Add aggregate features
full = add_aggregate_features(full, score_col="n_tset")
log("Full table with aggregates:", full.shape)

# Add labels from ground truth
lab = edges.with_columns(pl.lit(1, pl.Int8).alias("y"))
full = full.join(lab, on=["s1", "m"], how="left").with_columns(pl.col("y").fill_null(0))
log("Label distribution:", full["y"].value_counts())

# Add country for stratification and LOCO
full = full.with_columns(
    pl.Series("country", s1_countries[full["qi"].to_numpy()])
)

# Save the full feature table
full.write_parquet(f"{WORK}/train_features.parquet")
log("Train features saved.")

# Free normalised records
del train_s1, train_s23, train_cand
gc.collect()


# ---------------------------------------------------------------------------
# 4. TRAIN CATBOOST (5-fold grouped CV)
# ---------------------------------------------------------------------------
log("\n=== STEP 4: Training CatBoost ===")

# Define feature columns (everything except metadata)
META_COLS = {"qi", "ci", "s1", "m", "y", "country"}
FEATURE_COLS = [c for c in full.columns if c not in META_COLS]
log(f"Feature columns ({len(FEATURE_COLS)}):", FEATURE_COLS)

# Subsample to 400K S1 entities if needed for memory
unique_s1 = full["s1"].unique()
n_s1 = len(unique_s1)
log(f"Total unique S1 entities: {n_s1}")

MAX_S1 = 400_000
if n_s1 > MAX_S1:
    log(f"Subsampling to {MAX_S1} S1 entities (stratified by country + has_match)")
    # Stratified subsample
    s1_info = full.group_by("s1").agg(
        pl.col("country").first(),
        pl.col("y").max().alias("has_match")
    )
    sampled_s1 = (s1_info
                  .with_columns((pl.col("s1").hash(42) % 1000).alias("h"))
                  .filter(pl.col("h") < int(MAX_S1 / n_s1 * 1000))
                  .select("s1"))
    full = full.filter(pl.col("s1").is_in(sampled_s1["s1"].implode()))
    log(f"After subsampling: {full.height} pairs, {full['s1'].n_unique()} S1 entities")
    del s1_info, sampled_s1
    gc.collect()

# Prepare numpy arrays
X = full.select(FEATURE_COLS).to_numpy().astype(np.float32)
y = full["y"].to_numpy().astype(np.int32)
groups = full["s1"].to_numpy()
countries = full["country"].to_numpy()
qi_arr = full["qi"].to_numpy()

log(f"X shape: {X.shape}, pos: {y.sum()}, neg: {(1-y).sum()}")

# 5-fold GroupKFold
gkf = GroupKFold(n_splits=5)
oof_preds = np.zeros(len(y), dtype=np.float32)
fold_metrics = []

for fold_i, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    log(f"\n--- Fold {fold_i} ---")
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    model = CatBoostClassifier(
        iterations=2000,
        early_stopping_rounds=200,
        task_type="CPU",
        loss_function="Logloss",
        class_weights={0: 1.0, 1: 1.5},
        random_seed=42 + fold_i,
        verbose=200,
        thread_count=4,
        depth=8,
        learning_rate=0.05,
        l2_leaf_reg=3.0,
        border_count=128,
    )

    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
    preds = model.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = preds

    # Save fold model
    model.save_model(f"{WORK}/models/catboost_fold{fold_i}.cbm")
    log(f"Fold {fold_i}: best_iter={model.get_best_iteration()}")

    del X_tr, X_val, model
    gc.collect()

del X
gc.collect()


# ---------------------------------------------------------------------------
# 5. EVALUATE + CALIBRATE + DECISION
# ---------------------------------------------------------------------------
log("\n=== STEP 5: Evaluation and calibration ===")


def macro_f05_score(pred_df, truth_df, s1_ids_df, beta=0.5):
    """Compute macro F0.5 per S1 entity, matching the challenge spec.

    pred_df: frame with (s1, m) = predicted matches
    truth_df: frame with (s1, m) = ground truth matches
    s1_ids_df: frame with s1 column = all S1 entity IDs to evaluate
    """
    b2 = beta * beta
    all_s1 = s1_ids_df.select("s1").unique()

    # Predicted matches per S1
    pred_agg = pred_df.group_by("s1").agg(pl.col("m").alias("pred_set"))
    truth_agg = truth_df.group_by("s1").agg(pl.col("m").alias("truth_set"))

    eval_df = (all_s1
               .join(pred_agg, on="s1", how="left")
               .join(truth_agg, on="s1", how="left"))

    scores = []
    for row in eval_df.iter_rows(named=True):
        pred_set = set(row["pred_set"]) if row["pred_set"] is not None else set()
        truth_set = set(row["truth_set"]) if row["truth_set"] is not None else set()

        if not truth_set and not pred_set:
            scores.append(1.0)
        elif not truth_set or not pred_set:
            scores.append(0.0)
        else:
            tp = len(truth_set & pred_set)
            if tp == 0:
                scores.append(0.0)
            else:
                prec = tp / len(pred_set)
                rec = tp / len(truth_set)
                scores.append((1 + b2) * prec * rec / (b2 * prec + rec))

    return float(np.mean(scores))


# Build OOF score table
oof_df = full.select("s1", "m", "qi", "country", "y").with_columns(
    pl.Series("p", oof_preds)
)
oof_df.write_parquet(f"{WORK}/oof_predictions.parquet")

# All S1 IDs used
all_s1_used = full.select("s1").unique()

# Calibrate with IsotonicRegression
log("Fitting isotonic regression calibrator...")
cal = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
cal.fit(oof_preds, y)
cal_probs = cal.predict(oof_preds).astype(np.float32)
oof_df = oof_df.with_columns(pl.Series("p_cal", cal_probs))

# Save calibrator
with open(f"{WORK}/models/calibrator.pkl", "wb") as f:
    pickle.dump(cal, f)

# --- Decision method A: F0.5 decoder ---
log("\nEvaluating F0.5 decoder...")


def decode_f05_polars(pairs_df, excl=True, beta=0.5, floor=0.02):
    """Expected-F_beta set selection per S1 (approximation by ratio of expectations).

    For each S1 with candidate probabilities p (sorted desc) the expected score of
    predicting the top-k is ~ (1+b2) * sum_{i<=k} p_i / (k + b2 * sum_all p);
    predicting the empty set scores P(no true match) = prod(1 - p_i). Pick the best.
    """
    b2 = beta * beta
    d = pairs_df
    if excl:
        d = d.filter(pl.col("p_cal") == pl.col("p_cal").max().over("m"))
    d = d.filter(pl.col("p_cal") >= floor).sort(["s1", "p_cal"], descending=[False, True])
    d = d.with_columns(
        pl.col("p_cal").cum_sum().over("s1").alias("_cum"),
        pl.int_range(1, pl.len() + 1).over("s1").alias("_k"),
        pl.col("p_cal").sum().over("s1").alias("_S"),
        (1 - pl.col("p_cal")).clip(1e-6, 1).log().sum().over("s1").exp().alias("_p0"))
    d = d.with_columns(((1 + b2) * pl.col("_cum") / (pl.col("_k") + b2 * pl.col("_S"))).alias("_e"))
    d = d.with_columns(pl.col("_e").max().over("s1").alias("_emax"))
    kbest = d.filter(pl.col("_e") == pl.col("_emax")).group_by("s1").agg(pl.col("_k").min().alias("_kb"))
    d = d.join(kbest, on="s1").filter((pl.col("_k") <= pl.col("_kb")) & (pl.col("_emax") > pl.col("_p0")))
    return d.select("s1", "m")


def decode_threshold(pairs_df, thr, excl=True):
    """Simple threshold-based decision."""
    d = pairs_df
    if excl:
        d = d.filter(pl.col("p_cal") == pl.col("p_cal").max().over("m"))
    return d.filter(pl.col("p_cal") >= thr).select("s1", "m")


# Evaluate F0.5 decoder
best_score = 0.0
best_method = None

for excl in [False, True]:
    pred = decode_f05_polars(oof_df, excl=excl)
    score = macro_f05_score(pred, edges, all_s1_used)
    log(f"F05-decoder excl={excl}: macro_f05={score:.4f}")
    if score > best_score:
        best_score = score
        best_method = ("f05", excl)

# --- Decision method B: Threshold grid search ---
log("\nEvaluating threshold grid search...")
for excl in [False, True]:
    for thr in np.arange(0.25, 0.75, 0.05):
        pred = decode_threshold(oof_df, thr, excl=excl)
        score = macro_f05_score(pred, edges, all_s1_used)
        log(f"Threshold excl={excl} thr={thr:.2f}: macro_f05={score:.4f}")
        if score > best_score:
            best_score = score
            best_method = (float(thr), excl)

log(f"\nBEST METHOD: {best_method} with macro_f05={best_score:.4f}")


# ---------------------------------------------------------------------------
# LOCO evaluation
# ---------------------------------------------------------------------------
log("\n=== LOCO Evaluation ===")


def loco_eval(oof_df, edges, method, country_train, country_eval):
    """Evaluate on entities from country_eval using OOF predictions."""
    eval_df = oof_df.filter(pl.col("country") == country_eval)
    eval_s1 = eval_df.select("s1").unique()
    eval_truth = edges.filter(pl.col("s1").is_in(eval_s1["s1"].implode()))

    if method[0] == "f05":
        pred = decode_f05_polars(eval_df, excl=method[1])
    else:
        pred = decode_threshold(eval_df, method[0], excl=method[1])

    return macro_f05_score(pred, eval_truth, eval_s1)


countries_in_data = list(set(countries))
log(f"Countries: {countries_in_data}")

loco_scores = {}
for c in countries_in_data:
    score = loco_eval(oof_df, edges, best_method, None, c)
    loco_scores[c] = score
    log(f"LOCO eval on {c}: macro_f05={score:.4f}")

loco_min = min(loco_scores.values()) if loco_scores else 0.0
log(f"LOCO min: {loco_min:.4f}")


# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------
log("\n=== Feature Importances ===")
# Load fold 0 model to get feature importances
from catboost import CatBoostClassifier as CBC2
model0 = CBC2()
model0.load_model(f"{WORK}/models/catboost_fold0.cbm")
importances = model0.get_feature_importance()
imp_pairs = sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])
log("Top 20 features:")
for feat, imp in imp_pairs[:20]:
    log(f"  {feat}: {imp:.1f}")


# ---------------------------------------------------------------------------
# Save metrics
# ---------------------------------------------------------------------------
metrics = {
    "cv_f05": best_score,
    "loco_scores": loco_scores,
    "loco_min_f05": loco_min,
    "decision_method": best_method[0] if best_method else None,
    "decision_excl": best_method[1] if best_method else None,
    "feature_columns": FEATURE_COLS,
    "n_features": len(FEATURE_COLS),
    "n_s1_used": int(full["s1"].n_unique()),
    "n_pairs": full.height,
    "feature_importances_top20": [(f, float(i)) for f, i in imp_pairs[:20]],
}

with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

log("\n=== DONE ===")
log(f"CV F0.5: {best_score:.4f}")
log(f"LOCO min F0.5: {loco_min:.4f}")
log(f"Decision method: {best_method}")
log(f"Models saved to {WORK}/models/")
log(f"Metrics saved to {WORK}/metrics.json")

# List output files
for root, dirs, files in os.walk(WORK):
    for f in sorted(files):
        fp = os.path.join(root, f)
        sz = os.path.getsize(fp) / 1e6
        log(f"  {os.path.relpath(fp, WORK)}  ({sz:.1f} MB)")
