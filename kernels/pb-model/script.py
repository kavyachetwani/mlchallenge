"""
pb-model: Train CatBoost on train features, score test features, decode, write submission.
Reads feature parquets from pb-train-pipeline and pb-test-pipeline via kernel_sources.
5-fold grouped CV with isotonic calibration, F0.5-optimal set decoder.
"""
import os, sys, json, time, gc
import numpy as np

os.system("pip install -q polars catboost scikit-learn")

import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

START = time.time()
OUT = "/kaggle/working"

def elapsed():
    return time.time() - START

# ============================================================
# F0.5 DECODER (embedded to avoid dependency)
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
    b2 = beta * beta; n = len(p_sorted)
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
    if len(cand_ids) == 0: return [], 1.0
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs); p = probs[order]
    ef = expected_f_topk(p, beta)
    q0 = float(np.prod(1 - p))
    k_best = int(np.argmax(ef)) + 1
    if ef[k_best - 1] <= q0: return [], q0
    return [cand_ids[i] for i in order[:k_best]], float(ef[k_best - 1])

def f_beta(truth, pred, beta=0.5):
    """Per-entity F0.5."""
    truth, pred = set(truth), set(pred)
    if not truth and not pred: return 1.0
    if not truth or not pred: return 0.0
    tp = len(truth & pred)
    if tp == 0: return 0.0
    prec, rec = tp / len(pred), tp / len(truth)
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)

# ============================================================
# LOAD TRAIN FEATURES
# ============================================================
print("Loading train features...")
train_dir = "/kaggle/input/pb-train-pipeline"
feat_files = [f for f in os.listdir(train_dir) if f.startswith("features_train_") and f.endswith(".parquet")]
print(f"  Found: {feat_files}")

dfs = []
for f in sorted(feat_files):
    df = pl.read_parquet(os.path.join(train_dir, f))
    print(f"  {f}: {df.shape}")
    dfs.append(df)
train_df = pl.concat(dfs)
print(f"Train total: {train_df.shape} ({elapsed():.0f}s)")
del dfs; gc.collect()

# Feature columns (exclude s1_id, cand_id, label)
meta_cols = {"s1_id", "cand_id", "label"}
feat_cols = [c for c in train_df.columns if c not in meta_cols]
print(f"Features: {len(feat_cols)}")

X = train_df.select(feat_cols).to_pandas().values.astype(np.float32)
y = train_df["label"].to_numpy().astype(np.int32)
groups = train_df["s1_id"].to_numpy()
s1_ids_train = train_df["s1_id"].to_list()
cand_ids_train = train_df["cand_id"].to_list()
print(f"X: {X.shape}, pos rate: {y.mean():.4f}")

# ============================================================
# LOAD TRUTH
# ============================================================
truth_df = pl.read_parquet(os.path.join(train_dir, "train_truth.parquet"))
truth_map = {}
for row in truth_df.iter_rows(named=True):
    ms = row["matches"]
    truth_map[row["s1_id"]] = set(ms.split(",")) if ms else set()
del truth_df; gc.collect()
print(f"Truth: {len(truth_map)} S1s ({elapsed():.0f}s)")

# ============================================================
# 5-FOLD GROUPED CV
# ============================================================
N_FOLDS = 5
gkf = GroupKFold(n_splits=N_FOLDS)
oof_probs = np.zeros(len(y), dtype=np.float64)
models = []
calibrators = []

print(f"\nTraining {N_FOLDS}-fold CatBoost...")
for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
    t0 = time.time()
    print(f"\n--- Fold {fold+1}/{N_FOLDS}: train {len(tr_idx)}, val {len(va_idx)} ---")

    clf = CatBoostClassifier(
        iterations=800, depth=7, learning_rate=0.05,
        l2_leaf_reg=5, subsample=0.8, colsample_bylevel=0.7,
        scale_pos_weight=float(np.sum(y[tr_idx]==0)/max(np.sum(y[tr_idx]==1),1)),
        eval_metric="Logloss", random_seed=42+fold,
        verbose=100, task_type="CPU", thread_count=4,
    )
    clf.fit(X[tr_idx], y[tr_idx], eval_set=(X[va_idx], y[va_idx]), early_stopping_rounds=50)
    raw_p = clf.predict_proba(X[va_idx])[:, 1]

    # Isotonic calibration
    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso.fit(raw_p, y[va_idx])
    cal_p = iso.transform(raw_p)
    oof_probs[va_idx] = cal_p

    models.append(clf)
    calibrators.append(iso)

    # Fold F0.5 via decoder
    va_s1 = [s1_ids_train[i] for i in va_idx]
    va_cand = [cand_ids_train[i] for i in va_idx]
    s1_to_cands = {}
    for i, si in enumerate(va_s1):
        if si not in s1_to_cands: s1_to_cands[si] = ([], [])
        s1_to_cands[si][0].append(va_cand[i])
        s1_to_cands[si][1].append(cal_p[i])

    all_s1_in_val = set(va_s1)
    f05s = []
    for s1 in all_s1_in_val:
        cids, prbs = s1_to_cands[s1]
        pred_ids, _ = decode(cids, prbs)
        gt = truth_map.get(s1, set())
        f05s.append(f_beta(gt, set(pred_ids)))

    macro_f05 = np.mean(f05s) if f05s else 0
    print(f"  Fold {fold+1} F0.5 (decoder): {macro_f05:.4f} ({time.time()-t0:.0f}s)")

# ============================================================
# OVERALL CV SCORE
# ============================================================
print(f"\nComputing overall CV F0.5...")
s1_to_cands_all = {}
for i in range(len(s1_ids_train)):
    si = s1_ids_train[i]
    if si not in s1_to_cands_all: s1_to_cands_all[si] = ([], [])
    s1_to_cands_all[si][0].append(cand_ids_train[i])
    s1_to_cands_all[si][1].append(oof_probs[i])

f05_all = []
for s1 in truth_map:
    if s1 in s1_to_cands_all:
        cids, prbs = s1_to_cands_all[s1]
        pred_ids, _ = decode(cids, prbs)
        gt = truth_map[s1]
        f05_all.append(f_beta(gt, set(pred_ids)))
    else:
        gt = truth_map[s1]
        f05_all.append(1.0 if not gt else 0.0)

cv_f05 = np.mean(f05_all)
print(f"Overall CV F0.5: {cv_f05:.4f}")

# Also threshold-based for comparison
for thr in [0.3, 0.4, 0.5]:
    f05_thr = []
    for s1 in truth_map:
        if s1 in s1_to_cands_all:
            cids, prbs = s1_to_cands_all[s1]
            pred_ids = [c for c, p in zip(cids, prbs) if p >= thr]
            f05_thr.append(f_beta(truth_map[s1], set(pred_ids)))
        else:
            f05_thr.append(1.0 if not truth_map[s1] else 0.0)
    print(f"  Threshold {thr}: F0.5 = {np.mean(f05_thr):.4f}")

del X, y, groups, train_df, s1_to_cands_all, oof_probs; gc.collect()

# ============================================================
# SCORE TEST
# ============================================================
print(f"\nScoring test features... ({elapsed():.0f}s)")
test_dir = "/kaggle/input/pb-test-pipeline"
test_files = [f for f in os.listdir(test_dir) if f.startswith("features_test_") and f.endswith(".parquet")]
print(f"  Found: {test_files}")

# Load test S1 IDs for submission
test_s1_all = pl.read_parquet(os.path.join(test_dir, "test_s1_ids.parquet"))
id_col = test_s1_all.columns[0]
all_test_s1 = set(test_s1_all[id_col].to_list())
print(f"  Total test S1: {len(all_test_s1)}")
del test_s1_all; gc.collect()

matching_rows = []
candidate_rows = []

for tf in sorted(test_files):
    print(f"\n  Scoring {tf}...")
    tdf = pl.read_parquet(os.path.join(test_dir, tf))
    print(f"    {tdf.shape}")

    Xt = tdf.select(feat_cols).to_pandas().values.astype(np.float32)

    # Average calibrated predictions from all folds
    preds = np.zeros(len(Xt), dtype=np.float64)
    for fold_i, (clf, iso) in enumerate(zip(models, calibrators)):
        raw_p = clf.predict_proba(Xt)[:, 1]
        cal_p = iso.transform(raw_p)
        preds += cal_p
    preds /= N_FOLDS

    t_s1 = tdf["s1_id"].to_list()
    t_cid = tdf["cand_id"].to_list()

    # Group by S1 and decode
    s1_groups = {}
    for i in range(len(t_s1)):
        si = t_s1[i]
        if si not in s1_groups: s1_groups[si] = ([], [])
        s1_groups[si][0].append(t_cid[i])
        s1_groups[si][1].append(preds[i])

    for si, (cids, prbs) in s1_groups.items():
        pred_ids, _ = decode(cids, prbs)
        all_test_s1.discard(si)
        if pred_ids:
            matching_rows.append({"source1_entity_id": si,
                                  "matched_entity_ids": ",".join(pred_ids)})
        else:
            matching_rows.append({"source1_entity_id": si, "matched_entity_ids": ""})
        for c, p in zip(cids, prbs):
            candidate_rows.append({"source1_entity_id": si, "candidate_entity_id": c,
                                   "confidence_score": round(float(p), 6)})

    del Xt, tdf, preds; gc.collect()
    print(f"    Done ({elapsed():.0f}s)")

# S1s with no candidates -> predict empty
for si in all_test_s1:
    matching_rows.append({"source1_entity_id": si, "matched_entity_ids": ""})

print(f"\nWriting submission files...")
match_df = pl.DataFrame(matching_rows)
match_df.write_csv(f"{OUT}/matching_results.tsv", separator="\t")
print(f"  matching_results.tsv: {len(match_df)} rows")

cand_df = pl.DataFrame(candidate_rows)
cand_df.write_csv(f"{OUT}/candidate_pairs.tsv", separator="\t")
print(f"  candidate_pairs.tsv: {len(cand_df)} rows")

# Feature importance
fi = np.zeros(len(feat_cols))
for clf in models:
    fi += clf.get_feature_importance() / N_FOLDS
fi_order = np.argsort(-fi)
print("\nTop 20 features:")
for i in fi_order[:20]:
    print(f"  {feat_cols[i]}: {fi[i]:.2f}")

# Save metrics
metrics = {
    "cv_f05_decoder": round(cv_f05, 4),
    "n_test_s1": len(matching_rows),
    "n_test_candidates": len(candidate_rows),
    "n_matched": sum(1 for r in matching_rows if r["matched_entity_ids"]),
    "runtime_seconds": round(elapsed(), 1),
    "top10_features": {feat_cols[i]: round(fi[i],2) for i in fi_order[:10]},
}
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n{'='*60}")
print(f"Model pipeline done in {elapsed():.0f}s")
print(json.dumps(metrics, indent=2))

print("\nOutput files:")
for f in sorted(os.listdir(OUT)):
    fp = os.path.join(OUT, f)
    if os.path.isfile(fp):
        print(f"  {f}: {os.path.getsize(fp)/1e6:.1f} MB")
