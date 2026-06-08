"""
pb-block-train: Blocking for train data — generate candidate pairs per country.
Uses TF-IDF + sparse_dot_topn for scalable blocking over millions of records.
Three routes: (a) char-ngram TF-IDF cosine, (b) BM25 on name+addr, (c) exact key.
Evaluates recall using ground truth.
"""
import os
import sys
import json
import time
import gc
from collections import defaultdict

os.system("pip install -q polars rapidfuzz sparse_dot_topn scikit-learn rank_bm25")

import polars as pl
import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import awesome_cossim_topn

START = time.time()
OUT = "/kaggle/working"
NORM_DIR = "/kaggle/input/pb-norm-train"
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)

TOP_K = 50
MAX_CANDS_PER_S1 = 80


def elapsed():
    """Seconds since start."""
    return time.time() - START


# ============================================================
# Route A: Char n-gram TF-IDF + sparse_dot_topn
# ============================================================
def blocking_tfidf(s1_names, pool_names, top_k=50):
    """Block using char 3-5 gram TF-IDF cosine via sparse_dot_topn."""
    print(f"  Route A: TF-IDF blocking (top-{top_k}, {len(s1_names)} queries x {len(pool_names)} pool)...")
    t0 = time.time()

    # Fit TF-IDF on pool, transform both
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                  max_features=200000, sublinear_tf=True)
    pool_tfidf = vectorizer.fit_transform(pool_names)
    print(f"    Pool TF-IDF: {pool_tfidf.shape} in {time.time()-t0:.0f}s")

    # Process S1 in chunks to manage memory
    chunk_size = 50000
    all_results = []

    for start in range(0, len(s1_names), chunk_size):
        end = min(start + chunk_size, len(s1_names))
        s1_chunk = s1_names[start:end]
        s1_tfidf = vectorizer.transform(s1_chunk)

        # Compute top-K cosine similarities
        result = awesome_cossim_topn(s1_tfidf, pool_tfidf.T,
                                      top_k, 0.01, use_threads=True, n_jobs=4)

        # Extract (row, col, score) triples
        cx = result.tocoo()
        for i, j, v in zip(cx.row, cx.col, cx.data):
            all_results.append((start + i, j, float(v)))

        if end % 100000 == 0 or end == len(s1_names):
            print(f"    Processed {end}/{len(s1_names)} ({elapsed():.0f}s)")

        del s1_tfidf, result
        gc.collect()

    del pool_tfidf, vectorizer
    gc.collect()

    print(f"    Route A done: {len(all_results)} pairs in {time.time()-t0:.0f}s")
    return all_results


# ============================================================
# Route B: BM25 (chunked for memory)
# ============================================================
def blocking_bm25(s1_texts, pool_texts, pool_tokenized, top_k=30):
    """Block using BM25 on name+addr, processed in chunks."""
    from rank_bm25 import BM25Okapi

    print(f"  Route B: BM25 blocking (top-{top_k})...")
    t0 = time.time()

    # Build BM25 index on pool (may be large)
    # Subsample pool if too large
    max_pool = 1000000
    pool_indices = list(range(len(pool_tokenized)))
    if len(pool_tokenized) > max_pool:
        print(f"    Pool too large ({len(pool_tokenized)}), subsampling to {max_pool}")
        rng = np.random.default_rng(42)
        pool_indices = sorted(rng.choice(len(pool_tokenized), max_pool, replace=False))
        pool_subset = [pool_tokenized[i] for i in pool_indices]
    else:
        pool_subset = pool_tokenized

    bm25 = BM25Okapi(pool_subset)
    print(f"    BM25 index built ({len(pool_subset)} docs) in {time.time()-t0:.0f}s")

    all_results = []
    chunk_size = 10000

    for start in range(0, len(s1_texts), chunk_size):
        end = min(start + chunk_size, len(s1_texts))

        for i in range(start, end):
            query = s1_texts[i].split() if s1_texts[i] else []
            if not query:
                continue

            scores = bm25.get_scores(query)
            top_idx = np.argsort(-scores)[:top_k]

            for j in top_idx:
                if scores[j] > 0:
                    actual_j = pool_indices[j]
                    all_results.append((i, actual_j, float(scores[j])))

        if end % 50000 == 0 or end == len(s1_texts):
            print(f"    Processed {end}/{len(s1_texts)} ({elapsed():.0f}s)")

    del bm25
    gc.collect()

    print(f"    Route B done: {len(all_results)} pairs in {time.time()-t0:.0f}s")
    return all_results


# ============================================================
# Route C: Exact key blocking
# ============================================================
def blocking_exact_key(s1_records, pool_records, top_k=10):
    """Block using exact key: (house_number + first_street_word + city_token)."""
    print(f"  Route C: Exact key blocking (top-{top_k})...")
    t0 = time.time()

    # Build inverted index on pool
    key_to_pool = defaultdict(list)
    pool_hn = pool_records["house_number"].to_list()
    pool_ct = pool_records["city_token"].to_list()
    pool_addr = pool_records["addr_norm"].to_list()
    pool_name = pool_records["name_norm"].to_list()

    for i in range(len(pool_records)):
        hn = pool_hn[i] or ""
        ct = pool_ct[i] or ""
        addr = pool_addr[i] or ""
        tokens = addr.split()
        first_street = ""
        for t in tokens:
            if t != hn and len(t) > 1:
                first_street = t
                break
        key = f"{hn}|{first_street}|{ct}"
        if key != "||":
            key_to_pool[key].append(i)

    print(f"    Built {len(key_to_pool)} exact keys")

    s1_hn = s1_records["house_number"].to_list()
    s1_ct = s1_records["city_token"].to_list()
    s1_addr = s1_records["addr_norm"].to_list()
    s1_name_list = s1_records["name_norm"].to_list()

    all_results = []
    for idx in range(len(s1_records)):
        hn = s1_hn[idx] or ""
        ct = s1_ct[idx] or ""
        addr = s1_addr[idx] or ""
        tokens = addr.split()
        first_street = ""
        for t in tokens:
            if t != hn and len(t) > 1:
                first_street = t
                break
        key = f"{hn}|{first_street}|{ct}"

        if key in key_to_pool:
            s1_n = s1_name_list[idx] or ""
            s1_tok = set(s1_n.split()) if s1_n else set()
            candidates = key_to_pool[key]

            scored = []
            for pool_idx in candidates:
                p_name = pool_name[pool_idx] or ""
                p_tok = set(p_name.split()) if p_name else set()
                inter = len(s1_tok & p_tok)
                union = len(s1_tok | p_tok)
                score = inter / union if union > 0 else 0
                scored.append((pool_idx, score))

            scored.sort(key=lambda x: -x[1])
            for pool_idx, score in scored[:top_k]:
                all_results.append((idx, pool_idx, score))

        if (idx + 1) % 100000 == 0:
            print(f"    Processed {idx+1}/{len(s1_records)} ({elapsed():.0f}s)")

    print(f"    Route C done: {len(all_results)} pairs in {time.time()-t0:.0f}s")
    return all_results


# ============================================================
# Union and evaluate
# ============================================================
def union_and_save(route_a, route_b, route_c, s1_ids, pool_ids, max_per_s1=80):
    """Union candidates, convert indices to IDs, save."""
    pair_scores = {}  # (s1_idx, pool_idx) -> {scores}

    for s1_idx, pool_idx, score in route_a:
        key = (s1_idx, pool_idx)
        if key not in pair_scores:
            pair_scores[key] = [0, 0, 0, 0]  # routes_bitmask, score_a, score_b, score_c
        pair_scores[key][0] |= 1
        pair_scores[key][1] = max(pair_scores[key][1], score)

    for s1_idx, pool_idx, score in route_b:
        key = (s1_idx, pool_idx)
        if key not in pair_scores:
            pair_scores[key] = [0, 0, 0, 0]
        pair_scores[key][0] |= 2
        pair_scores[key][2] = max(pair_scores[key][2], score)

    for s1_idx, pool_idx, score in route_c:
        key = (s1_idx, pool_idx)
        if key not in pair_scores:
            pair_scores[key] = [0, 0, 0, 0]
        pair_scores[key][0] |= 4
        pair_scores[key][3] = max(pair_scores[key][3], score)

    # Group by S1, cap at max_per_s1
    s1_cands = defaultdict(list)
    for (s1_idx, pool_idx), (routes, sa, sb, sc) in pair_scores.items():
        best = max(sa, sb, sc)
        s1_cands[s1_idx].append((pool_idx, routes, sa, sb, sc, best))

    rows = []
    for s1_idx, cands in s1_cands.items():
        cands.sort(key=lambda x: -x[5])
        for pool_idx, routes, sa, sb, sc, best in cands[:max_per_s1]:
            rows.append({
                "s1_id": s1_ids[s1_idx],
                "cand_id": pool_ids[pool_idx],
                "route_bitmask": routes,
                "score_jaccard": round(sa, 4),
                "score_bm25": round(sb, 4),
                "score_exact": round(sc, 4),
                "best_route_score": round(best, 4),
            })

    del pair_scores, s1_cands
    gc.collect()

    return pl.DataFrame(rows)


def evaluate_recall(candidates_df, truth_map):
    """Evaluate blocking recall at various K values."""
    # Build candidate map
    cand_map = defaultdict(list)
    for s1_id, cand_id, score in zip(
        candidates_df["s1_id"].to_list(),
        candidates_df["cand_id"].to_list(),
        candidates_df["best_route_score"].to_list()
    ):
        cand_map[s1_id].append((cand_id, score))

    for s1 in cand_map:
        cand_map[s1].sort(key=lambda x: -x[1])

    recall_at = {}
    for k in [10, 20, 30, 50, 80]:
        found = 0
        total = 0
        for s1, matches in truth_map.items():
            top_k_cands = {c for c, _ in cand_map.get(s1, [])[:k]}
            found += len(matches & top_k_cands)
            total += len(matches)
        recall_at[k] = round(found / max(total, 1), 4)

    avg_cands = np.mean([len(v) for v in cand_map.values()]) if cand_map else 0
    return recall_at, round(avg_cands, 1)


# ============================================================
# Main
# ============================================================

# Find normalised train files
norm_files = sorted([f for f in os.listdir(NORM_DIR) if f.startswith("norm_train_") and f.endswith(".parquet")])
print(f"Found normalised files: {norm_files}")

# Load and parse ground truth
gt_path = os.path.join(NORM_DIR, "train_ground_truth.parquet")
gt = pl.read_parquet(gt_path)
print(f"Ground truth: {gt.shape}, columns: {gt.columns}")
print(f"Sample:\n{gt.head(5)}")

gt_s1_col = gt.columns[0]  # source1_entity_id
gt_match_col = gt.columns[1]  # matched_entity_ids

# Parse ground truth into map: s1_id -> set of match_ids
truth_map = {}
for row in gt.iter_rows(named=True):
    s1_id = row[gt_s1_col]
    match_str = str(row[gt_match_col]) if row[gt_match_col] is not None else ""
    if match_str and match_str != "None" and match_str != "nan" and match_str.strip():
        # Could be comma-separated, pipe-separated, or space-separated
        for sep in [",", "|", "\t"]:
            if sep in match_str:
                matches = {m.strip() for m in match_str.split(sep) if m.strip()}
                break
        else:
            matches = {match_str.strip()} if match_str.strip() else set()
        truth_map[s1_id] = matches
    else:
        truth_map[s1_id] = set()

n_with_match = sum(1 for v in truth_map.values() if v)
n_without = sum(1 for v in truth_map.values() if not v)
print(f"Ground truth parsed: {n_with_match} with matches, {n_without} without ({100*n_without/len(truth_map):.1f}% empty)")

del gt
gc.collect()

# Group files by country
countries = set()
source_files = {}
for f in norm_files:
    parts = f.replace("norm_train_", "").replace(".parquet", "")
    for src in ["source1", "source2", "source3"]:
        if src in parts:
            country = parts.replace(f"{src}_", "")
            source_files[(country, src)] = f
            countries.add(country)
            break

print(f"\nCountries: {sorted(countries)}")
print(f"Source files: {source_files}")

all_metrics = {}

for country in sorted(countries):
    print(f"\n{'='*60}")
    print(f"BLOCKING: country={country} ({elapsed():.0f}s)")

    checkpoint_path = f"{OUT}/candidates_train_{country}.parquet"
    if os.path.exists(checkpoint_path):
        print(f"  Already done, skipping")
        continue

    # Load S1
    s1_file = source_files.get((country, "source1"))
    if not s1_file:
        print(f"  No S1 file, skipping")
        continue

    s1 = pl.read_parquet(os.path.join(NORM_DIR, s1_file))
    s1_id_col = [c for c in s1.columns if "entity_id" in c.lower() or "id" in c.lower()][0]
    print(f"  S1: {len(s1)} rows, ID col: {s1_id_col}")

    # Load S2 + S3 pool
    pool_dfs = []
    pool_id_col = None
    for src in ["source2", "source3"]:
        sf = source_files.get((country, src))
        if sf:
            df = pl.read_parquet(os.path.join(NORM_DIR, sf))
            if pool_id_col is None:
                pool_id_col = [c for c in df.columns if "entity_id" in c.lower() or "id" in c.lower()][0]
            pool_dfs.append(df)
            print(f"  {src}: {len(df)} rows")

    pool = pl.concat(pool_dfs)
    print(f"  Pool: {len(pool)} rows, ID col: {pool_id_col}")
    del pool_dfs
    gc.collect()

    s1_ids = s1[s1_id_col].to_list()
    pool_ids = pool[pool_id_col].to_list()
    s1_names = s1["name_norm"].fill_null("").to_list()
    pool_names = pool["name_norm"].fill_null("").to_list()

    # Route A: TF-IDF
    route_a = blocking_tfidf(s1_names, pool_names, top_k=TOP_K)
    gc.collect()

    # Route B: BM25 (on name + addr combined)
    s1_texts = []
    for i in range(len(s1)):
        name = s1_names[i]
        addr = s1["addr_norm"][i] if "addr_norm" in s1.columns else ""
        addr = addr or ""
        s1_texts.append(f"{name} {addr}".strip())

    pool_texts = []
    pool_tokenized = []
    for i in range(len(pool)):
        name = pool_names[i]
        addr = pool["addr_norm"][i] if "addr_norm" in pool.columns else ""
        addr = addr or ""
        text = f"{name} {addr}".strip()
        pool_texts.append(text)
        pool_tokenized.append(text.split())

    route_b = blocking_bm25(s1_texts, pool_texts, pool_tokenized, top_k=30)
    del s1_texts, pool_texts, pool_tokenized
    gc.collect()

    # Route C: Exact key
    route_c = blocking_exact_key(s1, pool, top_k=TOP_K_EXACT if 'TOP_K_EXACT' in dir() else 10)
    gc.collect()

    # Union
    candidates = union_and_save(route_a, route_b, route_c, s1_ids, pool_ids, MAX_CANDS_PER_S1)
    print(f"  Union: {len(candidates)} pairs, {candidates['s1_id'].n_unique()} unique S1s")

    del route_a, route_b, route_c
    gc.collect()

    # Evaluate recall
    country_truth = {s1: m for s1, m in truth_map.items() if s1 in set(s1_ids)}
    country_truth_with_match = {s1: m for s1, m in country_truth.items() if m}
    print(f"  GT for {country}: {len(country_truth)} S1s, {len(country_truth_with_match)} with matches")

    if country_truth_with_match:
        recall_at, avg_c = evaluate_recall(candidates, country_truth_with_match)
        print(f"  Recall@K: {recall_at}")
        print(f"  Avg candidates per S1: {avg_c}")

        all_metrics[country] = {
            "recall": recall_at,
            "avg_candidates": avg_c,
            "n_pairs": len(candidates),
            "n_s1": int(candidates["s1_id"].n_unique()),
            "n_s1_with_match": len(country_truth_with_match),
        }
    else:
        all_metrics[country] = {"n_pairs": len(candidates), "n_s1": int(candidates["s1_id"].n_unique())}

    # Save checkpoint
    candidates.write_parquet(checkpoint_path)
    size_mb = os.path.getsize(checkpoint_path) / 1e6
    print(f"  Saved: {checkpoint_path} ({size_mb:.1f} MB)")

    del s1, pool, candidates, s1_ids, pool_ids, s1_names, pool_names
    gc.collect()

# Save metrics
total_elapsed = elapsed()
all_metrics["runtime_seconds"] = round(total_elapsed, 1)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)

print(f"\nAll blocking done in {total_elapsed:.0f}s")
print(json.dumps(all_metrics, indent=2, default=str))

print("\nOutput files:")
for f in sorted(os.listdir(OUT)):
    if f.endswith('.parquet'):
        size_mb = os.path.getsize(f"{OUT}/{f}") / 1e6
        print(f"  {f}: {size_mb:.1f} MB")
