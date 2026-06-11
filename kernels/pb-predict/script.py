"""
pb-predict: Score test features with trained models, calibrate, decode, write submission.
Outputs matching_results.tsv and candidate_pairs.tsv.
"""
import os
import sys
import json
import time
import gc
import pickle
from collections import defaultdict

os.system("pip install -q polars catboost scikit-learn")

import polars as pl
import numpy as np
from catboost import CatBoostClassifier

START = time.time()
OUT = "/kaggle/working"
FEAT_DIR = "/kaggle/input/pb-feat-test"
MODEL_DIR = "/kaggle/input/pb-model"
NORM_DIR = "/kaggle/input/pb-norm-test"
os.makedirs(f"{OUT}/output", exist_ok=True)
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)


def elapsed():
    return time.time() - START


# ============================================================
# F0.5 decoder (inlined)
# ============================================================
def _poisson_binomial_pmf(ps):
    """pmf[t] = P(sum of independent Bernoulli(ps) == t)."""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return pmf


def expected_f_topk(p_sorted, beta=0.5):
    """Expected F_beta of predicting top-k under independence."""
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


def decode_f05(cand_ids, probs, beta=0.5, max_k=20):
    """Return chosen_ids for one S1 entity using E[F0.5] decoder."""
    if len(cand_ids) == 0:
        return []
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs)
    p = probs[order]
    if max_k:
        p = p[:max_k]
    ef = expected_f_topk(p, beta)
    q0 = float(np.prod(1 - p))
    k_best = int(np.argmax(ef)) + 1
    if ef[k_best - 1] <= q0:
        return []
    ids_ordered = [cand_ids[i] for i in order[:max_k]] if max_k else [cand_ids[i] for i in order]
    return ids_ordered[:k_best]


def decode_threshold(cand_ids, probs, t_empty=0.5, t_add=0.3, ratio_to_top=0.5):
    """Threshold-based set selection."""
    if len(cand_ids) == 0:
        return []
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs)
    p_sorted = probs[order]
    ids_sorted = [cand_ids[i] for i in order]
    if p_sorted[0] < t_empty:
        return []
    result = [ids_sorted[0]]
    for i in range(1, len(p_sorted)):
        if p_sorted[i] >= t_add and p_sorted[i] >= ratio_to_top * p_sorted[0]:
            result.append(ids_sorted[i])
        else:
            break
    return result


# ============================================================
# Main
# ============================================================

# Load models
print("Loading models...")
models = []
for fold in range(5):
    model_path = os.path.join(MODEL_DIR, "models", f"catboost_fold{fold}.cbm")
    if os.path.exists(model_path):
        model = CatBoostClassifier()
        model.load_model(model_path)
        models.append(model)
        print(f"  Loaded fold {fold} model")

print(f"Loaded {len(models)} models")

# Load calibrator
cal_path = os.path.join(MODEL_DIR, "models", "calibrator.pkl")
with open(cal_path, "rb") as f:
    calibrator = pickle.load(f)
print("Loaded calibrator")

# Load feature columns
with open(os.path.join(MODEL_DIR, "models", "feature_cols.json")) as f:
    feat_cols = json.load(f)
print(f"Feature columns: {len(feat_cols)}")

# Load decision config
with open(os.path.join(MODEL_DIR, "models", "decision_config.json")) as f:
    decision_config = json.load(f)
print(f"Decision config: {decision_config}")

# Load all S1 IDs from test normalised files (to include S1s with no candidates)
all_test_s1_ids = set()
for f in os.listdir(NORM_DIR):
    if f.startswith("norm_test_source1_") and f.endswith(".parquet"):
        df = pl.read_parquet(os.path.join(NORM_DIR, f))
        id_col = [c for c in df.columns if "entity_id" in c.lower() or "id" in c.lower()][0]
        all_test_s1_ids.update(df[id_col].to_list())
        del df

print(f"Total test S1 IDs: {len(all_test_s1_ids)}")

# Process test features per country
feat_files = sorted([f for f in os.listdir(FEAT_DIR) if f.startswith("features_test_") and f.endswith(".parquet")])
print(f"Found feature files: {feat_files}")

all_predictions = {}  # s1_id -> list of (cand_id, calibrated_prob)
all_candidate_pairs = []  # for candidate_pairs.tsv

for ff in feat_files:
    country = ff.replace("features_test_", "").replace(".parquet", "")
    print(f"\n{'='*60}")
    print(f"Scoring: {country} ({elapsed():.0f}s)")

    checkpoint_path = f"{OUT}/checkpoints/preds_{country}.parquet"
    if os.path.exists(checkpoint_path):
        print(f"  Resuming from checkpoint")
        pred_df = pl.read_parquet(checkpoint_path)
    else:
        df = pl.read_parquet(os.path.join(FEAT_DIR, ff))
        print(f"  Features: {len(df)} rows, {len(df.columns)} cols")

        s1_ids = df["s1_id"].to_list()
        cand_ids = df["cand_id"].to_list()

        # Align feature columns
        available_cols = [c for c in feat_cols if c in df.columns]
        missing_cols = [c for c in feat_cols if c not in df.columns]
        if missing_cols:
            print(f"  Warning: {len(missing_cols)} missing features, filling with 0")
            for mc in missing_cols:
                df = df.with_columns(pl.lit(0.0).alias(mc))

        X = df.select(feat_cols).to_pandas().values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)

        # Average predictions across folds
        probs = np.zeros(len(X))
        for model in models:
            probs += model.predict_proba(X)[:, 1]
        probs /= len(models)

        # Calibrate
        cal_probs = calibrator.predict(probs)

        pred_df = pl.DataFrame({
            "s1_id": s1_ids,
            "cand_id": cand_ids,
            "raw_prob": probs.tolist(),
            "cal_prob": cal_probs.tolist(),
        })
        pred_df.write_parquet(checkpoint_path)

        del df, X
        gc.collect()

    # Group by S1 and decode
    for row in pred_df.iter_rows(named=True):
        s1_id = row["s1_id"]
        if s1_id not in all_predictions:
            all_predictions[s1_id] = []
        all_predictions[s1_id].append((row["cand_id"], row["cal_prob"]))

        # All candidate pairs
        all_candidate_pairs.append({"source1_entity_id": s1_id, "candidate_entity_id": row["cand_id"]})

    del pred_df
    gc.collect()

# ============================================================
# Apply decision layer
# ============================================================
print(f"\n{'='*60}")
print(f"Applying decision layer ({elapsed():.0f}s)")

winner = decision_config.get("winner", "decoder")
threshold_params = decision_config.get("threshold_params", {"t_empty": 0.5, "t_add": 0.3, "ratio_to_top": 0.5})

matching_results = []

# S1 entities with candidates
for s1_id, cands in all_predictions.items():
    cand_ids_list = [c for c, _ in cands]
    probs_list = [p for _, p in cands]

    if winner == "decoder":
        pred_ids = decode_f05(cand_ids_list, probs_list)
    else:
        pred_ids = decode_threshold(cand_ids_list, probs_list, **threshold_params)

    if pred_ids:
        matching_results.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": ", ".join(pred_ids),
        })
    else:
        matching_results.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": "",
        })

# S1 entities with NO candidates (predict empty = score 1.0 on singletons)
s1_with_cands = set(all_predictions.keys())
for s1_id in all_test_s1_ids:
    if s1_id not in s1_with_cands:
        matching_results.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": "",
        })

print(f"Total S1 predictions: {len(matching_results)}")
n_with_match = sum(1 for r in matching_results if r["matched_entity_ids"])
n_empty = len(matching_results) - n_with_match
print(f"  With matches: {n_with_match} ({100*n_with_match/len(matching_results):.1f}%)")
print(f"  Empty: {n_empty} ({100*n_empty/len(matching_results):.1f}%)")

# ============================================================
# Write submission files
# ============================================================
print(f"\n{'='*60}")
print(f"Writing submission files ({elapsed():.0f}s)")

# matching_results.tsv
matching_df = pl.DataFrame(matching_results)
matching_df.write_csv(f"{OUT}/output/matching_results.tsv", separator="\t")
print(f"  matching_results.tsv: {len(matching_df)} rows")

# candidate_pairs.tsv
cand_df = pl.DataFrame(all_candidate_pairs)
cand_df.write_csv(f"{OUT}/output/candidate_pairs.tsv", separator="\t")
print(f"  candidate_pairs.tsv: {len(cand_df)} rows")

# Metrics
metrics = {
    "n_s1_total": len(matching_results),
    "n_with_matches": n_with_match,
    "n_empty": n_empty,
    "n_candidate_pairs": len(all_candidate_pairs),
    "decision_method": winner,
    "runtime_seconds": round(elapsed(), 1),
}
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2, default=str)

print(f"\nPrediction done in {elapsed():.0f}s")
print(json.dumps(metrics, indent=2, default=str))

print("\nOutput files:")
for root, dirs, files in os.walk(OUT):
    for f in files:
        fp = os.path.join(root, f)
        size_mb = os.path.getsize(fp) / 1e6
        print(f"  {fp}: {size_mb:.1f} MB")
