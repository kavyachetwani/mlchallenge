"""
Kernel 2: kb-predict — Score test candidates with trained CatBoost models.

Reads test candidates from ber-block-test + ber-dense, computes the SAME features
as training (same function, same column order), scores with all 5 fold models,
calibrates, applies the winning decision method, and writes submission files.

Every S1 entity in test appears in matching_results.tsv, even if predicted empty.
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

from catboost import CatBoostClassifier
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist
from sklearn.calibration import IsotonicRegression

WORK = "/kaggle/working"
os.makedirs(f"{WORK}/output", exist_ok=True)

CAND_CAP = 30           # must match training
CHUNK_SIZE = 2_000_000


def log(*a):
    """Timestamped logger for progress tracking."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# 1. DISCOVER INPUT FILES
# ---------------------------------------------------------------------------
log("=== STEP 1: Discovering input files ===")

log("Full /kaggle/input/ listing:")
for root, dirs, files in os.walk("/kaggle/input"):
    level = root.replace("/kaggle/input", "").count(os.sep)
    indent = "  " * level
    log(f"{indent}{os.path.basename(root)}/")
    if level < 3:
        for f in sorted(files):
            fp = os.path.join(root, f)
            sz = os.path.getsize(fp) / 1e6
            log(f"{indent}  {f}  ({sz:.1f} MB)")


def find_file_global(filename):
    """Search all of /kaggle/input/ for a file by name."""
    for root, dirs, files in os.walk("/kaggle/input"):
        if filename in files:
            path = os.path.join(root, filename)
            log(f"  Found {filename} at {path}")
            return path
    raise FileNotFoundError(f"{filename} not found under /kaggle/input/")


log("\nLocating required files...")
TEST_S1N = find_file_global("test_s1n.parquet")
TEST_S23N = find_file_global("test_s23n.parquet")
TEST_CAND = find_file_global("test_cand.parquet")
TEST_DENSE = find_file_global("test_dense.parquet")

# From kb-train-v2 output
METRICS = find_file_global("metrics.json")
CALIBRATOR = find_file_global("calibrator.pkl")

# Find all 5 fold models
MODELS = []
for i in range(5):
    MODELS.append(find_file_global(f"catboost_fold{i}.cbm"))

log("All files located successfully.")


# ---------------------------------------------------------------------------
# 2. LOAD CONFIG FROM TRAINING
# ---------------------------------------------------------------------------
log("\n=== STEP 2: Loading training config ===")

with open(METRICS) as f:
    cfg = json.load(f)

FEATURE_COLS = cfg["feature_columns"]
DECISION_METHOD = cfg["decision_method"]
DECISION_EXCL = cfg["decision_excl"]
log(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")
log(f"Decision: method={DECISION_METHOD}, excl={DECISION_EXCL}")
log(f"Training CV F0.5: {cfg['cv_f05']:.4f}, LOCO min: {cfg['loco_min_f05']:.4f}")

# Load calibrator
with open(CALIBRATOR, "rb") as f:
    cal = pickle.load(f)
log("Calibrator loaded.")

# Load all 5 models
models = []
for mp in MODELS:
    m = CatBoostClassifier()
    m.load_model(mp)
    models.append(m)
log(f"Loaded {len(models)} CatBoost models.")


# ---------------------------------------------------------------------------
# 3. LOAD TEST CANDIDATES + PRUNE
# ---------------------------------------------------------------------------
log("\n=== STEP 3: Loading test candidates ===")

# Load and union TF-IDF + dense candidates
cand = pl.read_parquet(TEST_CAND)
log(f"  TF-IDF: {cand.height} pairs, cols: {cand.columns}")

dense = pl.read_parquet(TEST_DENSE)
log(f"  Dense: {dense.height} pairs, cols: {dense.columns}")

cand = cand.join(dense, on=["qi", "ci"], how="full", coalesce=True)
del dense
gc.collect()
log(f"  Union: {cand.height} pairs")

# Fill nulls
for col in cand.columns:
    if col in ("qi", "ci"):
        continue
    cand = cand.with_columns(
        pl.col(col).cast(pl.Float32).fill_null(0.0 if "score" in col else 999.0))

# Prune to top CAND_CAP per S1 (same as training)
score_cols = [c for c in cand.columns if c.endswith("_score")]
cand = cand.with_columns(
    pl.max_horizontal(*[pl.col(c) for c in score_cols]).alias("_best_block"))
cand = cand.with_columns(
    pl.col("_best_block").rank("ordinal", descending=True).over("qi")
    .cast(pl.UInt32).alias("_rank_in_s1"))
cand = cand.filter(pl.col("_rank_in_s1") <= CAND_CAP).drop("_rank_in_s1", "_best_block")
log(f"  After pruning: {cand.height} pairs ({cand.height / cand['qi'].n_unique():.1f} cands/S1)")

# Add entity IDs
test_s1_ids = pl.read_parquet(TEST_S1N, columns=["entity_id"])["entity_id"].to_numpy()
test_s23_ids = pl.read_parquet(TEST_S23N, columns=["entity_id"])["entity_id"].to_numpy()
cand = cand.with_columns(
    pl.Series("s1", test_s1_ids[cand["qi"].to_numpy()]),
    pl.Series("m", test_s23_ids[cand["ci"].to_numpy()])
)
log(f"Test candidates: {cand.height} pairs, {cand['s1'].n_unique()} S1 entities")


# ---------------------------------------------------------------------------
# 4. COMPUTE FEATURES (same as training)
# ---------------------------------------------------------------------------
log("\n=== STEP 4: Computing features ===")

test_s1 = pl.read_parquet(TEST_S1N)
test_s23 = pl.read_parquet(TEST_S23N)
log(f"Loaded normalised records: S1 {test_s1.shape}, S23 {test_s23.shape}")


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


# Pre-extract numpy string arrays
log("Pre-extracting string arrays...")
S1_COLS = {}
for c in ["name_clean", "name_core", "name_alt", "name_legal",
          "addr_clean", "addr_nums", "addr_words"]:
    if c in test_s1.columns:
        S1_COLS[c] = test_s1[c].to_numpy()
S23_COLS = {}
for c in ["name_clean", "name_core", "name_alt", "name_legal",
          "addr_clean", "addr_nums", "addr_words"]:
    if c in test_s23.columns:
        S23_COLS[c] = test_s23[c].to_numpy()
if "name_is_web" in test_s23.columns:
    S23_COLS["name_is_web"] = test_s23["name_is_web"].to_numpy().astype(np.float32)

S1_COLS["compact"] = np.array([s.replace(" ", "") for s in S1_COLS["name_core"]], dtype=object)
S23_COLS["compact"] = np.array([s.replace(" ", "") for s in S23_COLS["name_core"]], dtype=object)
S1_COLS["house_num"] = np.array([extract_house_number(s) for s in S1_COLS["addr_clean"]], dtype=object)
S23_COLS["house_num"] = np.array([extract_house_number(s) for s in S23_COLS["addr_clean"]], dtype=object)
S1_COLS["postal"] = np.array([extract_postal_code(s) for s in S1_COLS["addr_clean"]], dtype=object)
S23_COLS["postal"] = np.array([extract_postal_code(s) for s in S23_COLS["addr_clean"]], dtype=object)

del test_s1, test_s23
gc.collect()
log("String arrays ready.")


def token_jaccard_batch(arr_a, arr_b):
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


def token_containment_batch(arr_query, arr_cand):
    """Fraction of query tokens appearing in candidate."""
    out = np.zeros(len(arr_query), dtype=np.float32)
    for i in range(len(arr_query)):
        sq = set(arr_query[i].split()) if arr_query[i] else set()
        sc = set(arr_cand[i].split()) if arr_cand[i] else set()
        if not sq:
            out[i] = -1.0
        else:
            out[i] = len(sq & sc) / len(sq)
    return out


def shared_token_count_batch(arr_a, arr_b):
    """Count of shared tokens between two string arrays."""
    out = np.zeros(len(arr_a), dtype=np.float32)
    for i in range(len(arr_a)):
        sa = set(arr_a[i].split()) if arr_a[i] else set()
        sb = set(arr_b[i].split()) if arr_b[i] else set()
        out[i] = len(sa & sb)
    return out


# Compute features in chunks
qi_all = cand["qi"].to_numpy()
ci_all = cand["ci"].to_numpy()
n_pairs = len(qi_all)
log(f"Computing features for {n_pairs} pairs...")

feature_parts = []
for start in range(0, n_pairs, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, n_pairs)
    qi = qi_all[start:end]
    ci = ci_all[start:end]

    a = {k: v[qi] for k, v in S1_COLS.items()}
    b = {k: v[ci] for k, v in S23_COLS.items()}

    f = {}

    # --- Name similarities (same as training) ---
    f["n_ratio"] = _cp(a["name_core"], b["name_core"], fuzz.ratio)
    f["n_tset"] = _cp(a["name_core"], b["name_core"], fuzz.token_set_ratio)
    f["n_tsort"] = _cp(a["name_core"], b["name_core"], fuzz.token_sort_ratio)
    f["n_partial"] = _cp(a["name_core"], b["name_core"], fuzz.partial_ratio)
    f["n_jw"] = _cp(a["name_core"], b["name_core"], JaroWinkler.normalized_similarity)
    f["n_clean_tset"] = _cp(a["name_clean"], b["name_clean"], fuzz.token_set_ratio)
    f["n_clean_ratio"] = _cp(a["name_clean"], b["name_clean"], fuzz.ratio)

    has_alt = b.get("name_alt", np.array([""] * len(qi), dtype=object)) != ""
    if "name_alt" in b:
        f["n_alt_tset"] = np.where(has_alt,
                                   _cp(a["name_core"], b["name_alt"], fuzz.token_set_ratio), -1)
    else:
        f["n_alt_tset"] = np.full(len(qi), -1, dtype=np.float32)

    f["n_compact_ratio"] = _cp(a["compact"], b["compact"], fuzz.ratio)
    f["n_compact_partial"] = _cp(a["compact"], b["compact"], fuzz.partial_ratio)

    f["name_exact"] = (a["name_core"] == b["name_core"]).astype(np.float32)
    f["legal_eq"] = (a["name_legal"] == b["name_legal"]).astype(np.float32)
    f["legal_missing"] = ((a["name_legal"] == "") != (b["name_legal"] == "")).astype(np.float32)
    if "name_is_web" in b:
        f["b_is_web"] = b["name_is_web"]
    else:
        f["b_is_web"] = np.zeros(len(qi), dtype=np.float32)

    # --- Address similarities ---
    addr_empty = b["addr_clean"] == ""
    for nm, sc in [("a_ratio", fuzz.ratio), ("a_tset", fuzz.token_set_ratio),
                   ("a_partial", fuzz.partial_ratio), ("a_tsort", fuzz.token_sort_ratio)]:
        f[nm] = np.where(addr_empty, -1.0, _cp(a["addr_clean"], b["addr_clean"], sc))
    f["a_words_tset"] = np.where(addr_empty, -1.0,
                                 _cp(a["addr_words"], b["addr_words"], fuzz.token_set_ratio))
    f["a_jw"] = np.where(addr_empty, -1.0,
                         _cp(a["addr_clean"], b["addr_clean"], JaroWinkler.normalized_similarity))

    no_house = (a["house_num"] == "") | (b["house_num"] == "")
    f["house_num_eq"] = np.where(no_house, -1.0, (a["house_num"] == b["house_num"]).astype(np.float32))
    no_postal = (a["postal"] == "") | (b["postal"] == "")
    f["postal_eq"] = np.where(no_postal, -1.0, (a["postal"] == b["postal"]).astype(np.float32))
    postal_a = np.array([s[:3] if len(s) >= 3 else "" for s in a["postal"]], dtype=object)
    postal_b = np.array([s[:3] if len(s) >= 3 else "" for s in b["postal"]], dtype=object)
    no_prefix = (postal_a == "") | (postal_b == "")
    f["postal_prefix3"] = np.where(no_prefix, -1.0, (postal_a == postal_b).astype(np.float32))

    no_nums = (a["addr_nums"] == "") | (b["addr_nums"] == "")
    f["num_tset"] = np.where(no_nums, -1.0,
                             _cp(a["addr_nums"], b["addr_nums"], fuzz.token_set_ratio))
    f["b_addr_empty"] = addr_empty.astype(np.float32)

    # --- Token-level ---
    f["name_jaccard"] = token_jaccard_batch(a["name_core"], b["name_core"])
    f["addr_jaccard"] = token_jaccard_batch(a["addr_clean"], b["addr_clean"])
    f["name_containment"] = token_containment_batch(a["name_core"], b["name_core"])
    f["name_shared_tokens"] = shared_token_count_batch(a["name_core"], b["name_core"])

    # --- Length ---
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

    f["x_nameb_in_addra"] = _cp(b["name_core"], a["addr_clean"], fuzz.partial_ratio)

    feature_parts.append(pl.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()}))
    log(f"  Chunk {start // CHUNK_SIZE}: {len(qi)} pairs featurised")
    del f, a, b
    gc.collect()

features = pl.concat(feature_parts)
del feature_parts
gc.collect()
log(f"Features computed: {features.shape}")

# Merge blocking scores + features
blocking_cols = [c for c in cand.columns if c not in ("qi", "ci", "s1", "m")]
full = pl.concat([
    cand.select(["qi", "ci", "s1", "m"] + blocking_cols),
    features
], how="horizontal")
del features, cand
gc.collect()

# --- Aggregate features (same as training) ---
log("Computing aggregate features...")
agg_score = "n_tset"
full = full.with_columns([
    pl.col(agg_score).rank("ordinal", descending=True).over("qi").cast(pl.Float32).alias("agg_rank"),
    (pl.col(agg_score) - pl.col(agg_score).max().over("qi")).alias("agg_gap_to_best"),
    (pl.col(agg_score) / pl.col(agg_score).max().over("qi").clip(lower_bound=0.01)).alias("agg_ratio_to_best"),
    pl.len().over("qi").cast(pl.Float32).alias("agg_n_cands"),
    (pl.col("n_tset") > 80).sum().over("qi").cast(pl.Float32).alias("agg_n_high_sim"),
    pl.col(agg_score).mean().over("qi").alias("agg_mean_score"),
    pl.col(agg_score).std().over("qi").fill_null(0.0).alias("agg_std_score"),
    (pl.len().over("qi") == 1).cast(pl.Float32).alias("agg_single_cand"),
])

g = full.group_by("qi").agg(
    pl.col(agg_score).sort(descending=True).slice(0, 1).first().alias("_best"),
    pl.col(agg_score).sort(descending=True).slice(1, 1).first().alias("_second"))
full = (full.join(g, on="qi", how="left")
        .with_columns((pl.col("_best") - pl.col("_second").fill_null(0.0)).alias("agg_margin"))
        .drop("_best", "_second"))
del g
gc.collect()

log(f"Full test table: {full.shape}")


# ---------------------------------------------------------------------------
# 5. SCORE WITH ALL 5 MODELS + CALIBRATE (chunked to stay under 30GB)
# ---------------------------------------------------------------------------
log("\n=== STEP 5: Scoring with ensemble (chunked) ===")

available_cols = set(full.columns)
missing = [c for c in FEATURE_COLS if c not in available_cols]
if missing:
    log(f"WARNING: Missing feature columns: {missing}")
    log(f"Available: {sorted(available_cols)}")
    sys.exit(1)

SCORE_CHUNK = 5_000_000
n_total = full.height
preds = np.zeros(n_total, dtype=np.float32)

for start in range(0, n_total, SCORE_CHUNK):
    end = min(start + SCORE_CHUNK, n_total)
    X_chunk = full[start:end].select(FEATURE_COLS).to_numpy().astype(np.float32)
    chunk_preds = np.zeros(end - start, dtype=np.float64)
    for model in models:
        chunk_preds += model.predict_proba(X_chunk)[:, 1]
    chunk_preds /= len(models)
    preds[start:end] = chunk_preds.astype(np.float32)
    del X_chunk, chunk_preds
    gc.collect()
    log(f"  Scored chunk {start // SCORE_CHUNK}: rows {start}-{end}, mean={preds[start:end].mean():.4f}")

log(f"Ensemble mean pred: {preds.mean():.4f}")

cal_preds = cal.predict(preds.astype(np.float64)).astype(np.float32)
log(f"Calibrated mean: {cal_preds.mean():.4f}")

# Build score table — keep only s1, m, scores; drop the big feature frame
score_df = full.select("s1", "m", "qi").with_columns(
    pl.Series("p", preds),
    pl.Series("p_cal", cal_preds)
)
del full, preds, cal_preds
gc.collect()

score_df.write_parquet(f"{WORK}/test_scores.parquet")
log(f"Scores saved: {score_df.shape}")


# ---------------------------------------------------------------------------
# 6. APPLY DECISION METHOD + WRITE SUBMISSION
# ---------------------------------------------------------------------------
log("\n=== STEP 6: Decoding predictions ===")


def decode_f05_polars(pairs_df, excl=True, beta=0.5, floor=0.02):
    """Expected-F_beta set selection per S1 (ratio-of-expectations approximation)."""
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
    d = d.with_columns(
        ((1 + b2) * pl.col("_cum") / (pl.col("_k") + b2 * pl.col("_S"))).alias("_e"))
    d = d.with_columns(pl.col("_e").max().over("s1").alias("_emax"))
    kbest = (d.filter(pl.col("_e") == pl.col("_emax"))
             .group_by("s1").agg(pl.col("_k").min().alias("_kb")))
    d = d.join(kbest, on="s1").filter(
        (pl.col("_k") <= pl.col("_kb")) & (pl.col("_emax") > pl.col("_p0")))
    return d.select("s1", "m")


def decode_threshold(pairs_df, thr, excl=True):
    """Simple threshold-based decision."""
    d = pairs_df
    if excl:
        d = d.filter(pl.col("p_cal") == pl.col("p_cal").max().over("m"))
    return d.filter(pl.col("p_cal") >= thr).select("s1", "m")


# Apply the winning decision method from training
if DECISION_METHOD == "f05":
    log(f"Using F0.5 decoder (excl={DECISION_EXCL})")
    pred = decode_f05_polars(score_df, excl=DECISION_EXCL)
else:
    log(f"Using threshold={DECISION_METHOD} (excl={DECISION_EXCL})")
    pred = decode_threshold(score_df, DECISION_METHOD, excl=DECISION_EXCL)

log(f"Predictions: {pred.height} matches for {pred['s1'].n_unique()} S1 entities")


# ---------------------------------------------------------------------------
# 7. WRITE SUBMISSION FILES
# ---------------------------------------------------------------------------
log("\n=== STEP 7: Writing submission files ===")

# Get ALL test S1 entity IDs (every one must appear in output)
all_test_s1_path = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "test_source1.tsv" in files:
        all_test_s1_path = os.path.join(root, "test_source1.tsv")
        break
log(f"Test S1 source: {all_test_s1_path}")

all_test_s1 = pl.read_csv(all_test_s1_path, separator="\t", quote_char=None,
                           columns=["entity_id"])
all_s1_ids = all_test_s1["entity_id"].to_list()
log(f"Total test S1 entities: {len(all_s1_ids)}")


def write_submission(path, s1_ids, pairs_df, col_name):
    """Write one row per S1 id with comma-joined matched ids. Empty if no match."""
    agg = (pairs_df.group_by("s1")
           .agg(pl.col("m").unique(maintain_order=True).str.join(",").alias(col_name)))
    out = (pl.DataFrame({"source1_entity_id": s1_ids})
           .join(agg.rename({"s1": "source1_entity_id"}), on="source1_entity_id", how="left")
           .with_columns(pl.col(col_name).fill_null("")))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"source1_entity_id\t{col_name}\n")
        for a, b in out.iter_rows():
            f.write(f"{a}\t{b}\n")
    log(f"Written {path}: {out.height} rows")


# matching_results.tsv — final predictions
write_submission(f"{WORK}/output/matching_results.tsv", all_s1_ids, pred, "matched_entity_ids")

# candidate_pairs.tsv — all scored candidate pairs
write_submission(f"{WORK}/output/candidate_pairs.tsv", all_s1_ids, score_df.select("s1", "m"),
                 "candidate_entity_ids")

# Stats
n_with_match = pred["s1"].n_unique()
n_total = len(all_s1_ids)
log(f"\nS1 with >= 1 match: {n_with_match} / {n_total} ({100 * n_with_match / n_total:.1f}%)")
log(f"Total predicted matches: {pred.height}")

# Per-country stats (if country info available)
try:
    test_s1_meta = pl.read_parquet(TEST_S1N, columns=["entity_id", "country"])
    country_stats = (pred.join(test_s1_meta.rename({"entity_id": "s1"}), on="s1", how="left")
                     .group_by("country").agg(pl.len().alias("matches"), pl.col("s1").n_unique().alias("s1_with_match")))
    log(f"Per-country stats:\n{country_stats}")
except Exception as e:
    log(f"Could not compute country stats: {e}")

log("\n=== DONE ===")

# List output files
for root, dirs, files in os.walk(WORK):
    for f in sorted(files):
        fp = os.path.join(root, f)
        sz = os.path.getsize(fp) / 1e6
        log(f"  {os.path.relpath(fp, WORK)}  ({sz:.1f} MB)")
