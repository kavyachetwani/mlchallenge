"""
pb-submit: ALL-IN-ONE kernel. Norm -> block -> features -> train -> predict -> submission.
Designed to finish in ~5h on Kaggle CPU (4 cores, 30GB RAM).
Key speedups: word-level TF-IDF (not char n-grams), subsample train S1 to 400K,
fewer features, LightGBM, chunked processing.
"""
import os, sys, json, time, re, gc, unicodedata, pickle
from collections import defaultdict
from math import log

os.system("pip install -q polars cleanco rapidfuzz sparse_dot_topn scikit-learn lightgbm")

import polars as pl
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import awesome_cossim_topn
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein, JaroWinkler
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

START = time.time()
OUT = "/kaggle/working"
CKPT = f"{OUT}/ckpt"
os.makedirs(CKPT, exist_ok=True)

# --- PARAMS ---
TFIDF_TOP_K = 20
TFIDF_THRESH = 0.1
MAX_PER_S1 = 20
TRAIN_SUBSAMPLE = 400000  # subsample train S1 for speed
N_FOLDS = 5

def elapsed():
    """Seconds since start."""
    return time.time() - START

def time_ok(limit_s=39600):
    """True if we have time left (default 11h safety margin on 12h limit)."""
    return elapsed() < limit_s

# ============================================================
# NORMALISATION (lightweight)
# ============================================================
ABBREVS = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "ln": "lane", "dr": "drive", "ct": "court", "cir": "circle",
    "pl": "place", "sq": "square", "hwy": "highway", "pkwy": "parkway",
    "apt": "apartment", "av": "avenue", "bd": "boulevard",
    "r": "rue", "imp": "impasse", "all": "allee", "ch": "chemin",
    "rte": "route", "crs": "cours",
}
_ABB_PAT = re.compile(r'\b(' + '|'.join(re.escape(k) for k in sorted(ABBREVS, key=len, reverse=True)) + r')\b')
_POSTAL = re.compile(r'\b(\d{5,6})\b')
_HOUSE = re.compile(r'^(\d+[a-z]?)\b')
_JUNK = re.compile(r'<<|>>|unit\s+unit', re.IGNORECASE)

try:
    from cleanco import basename as _clean_name
except ImportError:
    def _clean_name(n): return n

def _strip(t):
    """NFKD accent strip."""
    return ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c))

def _norm(t):
    """Base text normalisation."""
    if not t or str(t) in ('None','nan',''): return ""
    t = _strip(str(t)).casefold().replace('&', ' and ')
    t = _JUNK.sub(' ', t)
    t = re.sub(r'[^\w\s\-]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def norm_records(df, nc, ac, ic):
    """Normalise name+address columns, return list of record dicts keyed by entity_id."""
    ids = df[ic].to_list()
    names = df[nc].to_list()
    addrs = df[ac].to_list() if ac and ac in df.columns else [""]*len(ids)
    records = {}
    for i in range(len(ids)):
        n = _norm(names[i]); nn = _clean_name(n) if n else ""
        lf = n.replace(nn,"").strip() if nn != n else ""
        a = _norm(addrs[i]) if addrs[i] else ""
        a = _ABB_PAT.sub(lambda m: ABBREVS[m.group(0)], a) if a else ""
        pc = ""; m = _POSTAL.search(a)
        if m: pc = m.group(1)
        hn = ""; m = _HOUSE.search(a)
        if m: hn = m.group(1)
        toks = a.split()
        city = toks[-1] if toks else ""
        ns = " ".join(sorted(nn.split())) if nn else ""
        records[ids[i]] = {"nn": nn, "ns": ns, "lf": lf, "an": a,
                           "pc": pc, "hn": hn, "ct": city}
        if (i+1) % 500000 == 0:
            print(f"      norm {i+1}/{len(ids)} ({elapsed():.0f}s)")
    return records

# ============================================================
# BLOCKING (word-level TF-IDF — 10x faster than char n-grams)
# ============================================================
def block_tfidf_word(s1_ids, s1_recs, pool_ids, pool_recs):
    """Word-level TF-IDF blocking. Returns list of (s1_idx, pool_idx, score)."""
    s1_texts = [s1_recs[sid]["nn"] + " " + s1_recs[sid]["an"] for sid in s1_ids]
    pool_texts = [pool_recs[pid]["nn"] + " " + pool_recs[pid]["an"] for pid in pool_ids]
    print(f"    TF-IDF word blocking ({len(s1_texts)} x {len(pool_texts)})...")
    t0 = time.time()
    vec = TfidfVectorizer(analyzer='word', max_df=0.01, min_df=2, max_features=500000, sublinear_tf=True)
    pool_tf = vec.fit_transform(pool_texts)
    print(f"      Pool vectorised: {pool_tf.shape} in {time.time()-t0:.0f}s")
    results = []
    chunk = 100000
    for s in range(0, len(s1_texts), chunk):
        e = min(s + chunk, len(s1_texts))
        s1_tf = vec.transform(s1_texts[s:e])
        sim = awesome_cossim_topn(s1_tf, pool_tf.T, TFIDF_TOP_K, TFIDF_THRESH,
                                   use_threads=True, n_jobs=4)
        cx = sim.tocoo()
        for i, j, v in zip(cx.row, cx.col, cx.data):
            results.append((s + i, j, float(v)))
        del s1_tf, sim; gc.collect()
        print(f"      {e}/{len(s1_texts)} ({elapsed():.0f}s)")
    del pool_tf, vec; gc.collect()
    print(f"    TF-IDF done: {len(results)} pairs ({time.time()-t0:.0f}s)")
    return results

def block_exact(s1_ids, s1_recs, pool_ids, pool_recs):
    """Exact key blocking: (house_number, city)."""
    print(f"    Exact key blocking...")
    t0 = time.time()
    key2pool = defaultdict(list)
    for pi, pid in enumerate(pool_ids):
        r = pool_recs[pid]
        hn = r["hn"]; ct = r["ct"]
        if hn or ct: key2pool[f"{hn}|{ct}"].append(pi)
    results = []
    for si, sid in enumerate(s1_ids):
        r = s1_recs[sid]
        key = f"{r['hn']}|{r['ct']}"
        if key in key2pool:
            sn = set(r["nn"].split()) if r["nn"] else set()
            scored = []
            for pi in key2pool[key]:
                pn = set(pool_recs[pool_ids[pi]]["nn"].split()) if pool_recs[pool_ids[pi]]["nn"] else set()
                u = len(sn | pn)
                scored.append((pi, len(sn & pn)/u if u else 0))
            scored.sort(key=lambda x: -x[1])
            for pi, sc in scored[:10]:
                results.append((si, pi, sc))
    print(f"    Exact done: {len(results)} pairs ({time.time()-t0:.0f}s)")
    return results

def merge_candidates(tfidf_pairs, s1_ids, pool_ids):
    """Cap TF-IDF pairs at MAX_PER_S1."""
    s1_cands = defaultdict(list)
    for si, pi, sc in tfidf_pairs:
        s1_cands[si].append((pi, sc))
    rows = []
    for si, cands in s1_cands.items():
        cands.sort(key=lambda x: -x[1])
        for pi, sc in cands[:MAX_PER_S1]:
            rows.append((s1_ids[si], pool_ids[pi], sc, 1))
    del s1_cands; gc.collect()
    return rows

# ============================================================
# FEATURES (lean set ~25 features)
# ============================================================
def pair_features(s1r, cr, block_sc, route):
    """Compute features for one pair. ~25 features, no slow partial_ratio."""
    nn1 = s1r["nn"] or ""; nn2 = cr["nn"] or ""
    ns1 = s1r["ns"] or ""; ns2 = cr["ns"] or ""
    a1 = s1r["an"] or ""; a2 = cr["an"] or ""
    f = [
        Levenshtein.normalized_similarity(nn1, nn2),       # 0 nn_lev
        JaroWinkler.similarity(nn1, nn2),                  # 1 nn_jw
        fuzz.token_set_ratio(nn1, nn2) / 100.0,            # 2 nn_tsr
        Levenshtein.normalized_similarity(ns1, ns2),       # 3 ns_lev
        JaroWinkler.similarity(ns1, ns2),                  # 4 ns_jw
        Levenshtein.normalized_similarity(a1, a2),         # 5 a_lev
        JaroWinkler.similarity(a1, a2),                    # 6 a_jw
        fuzz.token_set_ratio(a1, a2) / 100.0,              # 7 a_tsr
        # combined
        Levenshtein.normalized_similarity(nn1+" "+a1, nn2+" "+a2),  # 8 comb_lev
        fuzz.token_set_ratio(nn1+" "+a1, nn2+" "+a2) / 100.0,      # 9 comb_tsr
        # exact
        float(s1r["pc"]==cr["pc"] and s1r["pc"]!=""),      # 10 pc_eq
        float(s1r["pc"]=="" or cr["pc"]==""),               # 11 pc_miss
        float(s1r["hn"]==cr["hn"] and s1r["hn"]!=""),      # 12 hn_eq
        float(s1r["ct"]==cr["ct"] and s1r["ct"]!=""),      # 13 city_eq
        float(s1r["lf"]==cr["lf"] and s1r["lf"]!=""),      # 14 lf_eq
        float(s1r["lf"]=="" and cr["lf"]==""),              # 15 lf_miss
        # token overlap
        0, 0, 0,                                            # 16,17,18 filled below
        # lengths
        min(len(nn1),len(nn2))/(max(len(nn1),len(nn2)) or 1),  # 19 nlen_ratio
        min(len(a1),len(a2))/(max(len(a1),len(a2)) or 1),      # 20 alen_ratio
        # blocking
        block_sc,                                           # 21
        float(route),                                       # 22
    ]
    # token overlap
    st1 = set(nn1.split()) if nn1 else set()
    st2 = set(nn2.split()) if nn2 else set()
    inter = len(st1 & st2); union = len(st1 | st2)
    f[16] = inter / union if union else 0  # jaccard
    f[17] = inter / len(st1) if st1 else 0  # contain_s1
    f[18] = inter / len(st2) if st2 else 0  # contain_c
    return f

FEAT_NAMES = [
    "nn_lev","nn_jw","nn_tsr","ns_lev","ns_jw",
    "a_lev","a_jw","a_tsr","comb_lev","comb_tsr",
    "pc_eq","pc_miss","hn_eq","city_eq","lf_eq","lf_miss",
    "jaccard","contain_s1","contain_c",
    "nlen_ratio","alen_ratio","block_sc","route",
]

# ============================================================
# F0.5 DECODER
# ============================================================
def _pb_pmf(ps):
    """Poisson-binomial PMF."""
    pmf = np.zeros(len(ps)+1); pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:]*(1-p) + pmf[:-1]*p
        pmf[0] *= (1-p)
    return pmf

def decode_f05(cand_ids, probs):
    """F0.5-optimal set decoder."""
    if not cand_ids: return [], 1.0
    probs = np.clip(np.asarray(probs, float), 0, 1)
    order = np.argsort(-probs); p = probs[order]
    n = len(p); b2 = 0.25
    ef = np.zeros(n)
    for k in range(1, n+1):
        pa = _pb_pmf(p[:k]); pb = _pb_pmf(p[k:])
        a = np.arange(k+1)[:,None]; b = np.arange(n-k+1)[None,:]
        f = (1+b2)*a/(b2*(a+b)+k)
        ef[k-1] = (pa[:,None]*pb[None,:]*f).sum()
    q0 = float(np.prod(1-p))
    kb = int(np.argmax(ef))+1
    if ef[kb-1] <= q0: return [], q0
    return [cand_ids[i] for i in order[:kb]], float(ef[kb-1])

def f05_score(truth, pred):
    """Per-entity F0.5."""
    truth, pred = set(truth), set(pred)
    if not truth and not pred: return 1.0
    if not truth or not pred: return 0.0
    tp = len(truth & pred)
    if tp == 0: return 0.0
    pr, rc = tp/len(pred), tp/len(truth)
    return 1.25*pr*rc/(0.25*pr+rc)

# ============================================================
# DISCOVER DATA FILES
# ============================================================
tsvs = {}
for root, _, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith('.tsv'): tsvs[f] = os.path.join(root, f)
print(f"TSVs found: {list(tsvs.keys())}")

def find_file(keyword, split):
    """Find TSV path matching keyword and split."""
    for fname, fpath in tsvs.items():
        fl = fname.lower()
        if split in fl and keyword in fl: return fpath
    return None

train_s1 = find_file("source1", "train") or find_file("source_1", "train")
train_s2 = find_file("source2", "train") or find_file("source_2", "train")
train_s3 = find_file("source3", "train") or find_file("source_3", "train")
train_gt = find_file("ground_truth", "train") or find_file("truth", "train")
test_s1 = find_file("source1", "test") or find_file("source_1", "test")
test_s2 = find_file("source2", "test") or find_file("source_2", "test")
test_s3 = find_file("source3", "test") or find_file("source_3", "test")

print(f"Train S1: {train_s1}")
print(f"Train GT: {train_gt}")
print(f"Test S1:  {test_s1}")

def find_cols(df):
    """Auto-detect name, address, country, id columns."""
    nc = ac = cc = ic = None
    for c in df.columns:
        cl = c.lower()
        if "name" in cl and nc is None: nc = c
        if "address" in cl or "addr" in cl: ac = c
        if "country" in cl: cc = c
        if "entity_id" in cl: ic = c
    return nc, ac, cc, ic

# ============================================================
# PARSE GROUND TRUTH
# ============================================================
print(f"\nParsing ground truth...")
gt = pl.read_csv(train_gt, separator="\t", quote_char=None, infer_schema_length=10000)
gc1, gc2 = gt.columns[0], gt.columns[1]
truth_map = {}
for row in gt.iter_rows(named=True):
    s1 = row[gc1]; ms = str(row[gc2]) if row[gc2] is not None else ""
    if ms and ms not in ("None","nan",""):
        truth_map[s1] = {m.strip() for m in ms.split(",") if m.strip()}
    else:
        truth_map[s1] = set()
gt_pairs = set()
for s1, ms in truth_map.items():
    for m in ms: gt_pairs.add((s1, m))
n_pos = sum(1 for v in truth_map.values() if v)
print(f"  {len(truth_map)} S1 entities, {n_pos} with matches, {len(gt_pairs)} pairs")
del gt; gc.collect()

# ============================================================
# PHASE 1: TRAIN — norm + block + features per country
# ============================================================
print(f"\n{'='*60}")
print(f"PHASE 1: TRAIN FEATURES ({elapsed():.0f}s)")

# Read train S1, subsample
s1_df = pl.read_csv(train_s1, separator="\t", quote_char=None, infer_schema_length=10000)
nc, ac, cc, ic = find_cols(s1_df)
print(f"  Full train S1: {len(s1_df)}")

# Stratified subsample by country
sampled = s1_df.sample(n=min(TRAIN_SUBSAMPLE, len(s1_df)), seed=42, shuffle=True)
countries_train = sampled[cc].unique().to_list()
print(f"  Subsampled to {len(sampled)}, countries: {countries_train}")
sampled_ids = set(sampled[ic].to_list())
del s1_df; gc.collect()

all_train_X = []
all_train_y = []
all_train_s1ids = []
all_train_cids = []

for country in sorted(countries_train, key=str):
    csafe = str(country).lower().strip().replace(" ","_")
    ckpt_path = f"{CKPT}/train_{csafe}.pkl"

    if os.path.exists(ckpt_path):
        print(f"\n  [{country}] Loading checkpoint...")
        with open(ckpt_path, "rb") as f:
            d = pickle.load(f)
        all_train_X.append(d["X"]); all_train_y.append(d["y"])
        all_train_s1ids.extend(d["s1ids"]); all_train_cids.extend(d["cids"])
        continue

    print(f"\n  [{country}] Processing ({elapsed():.0f}s)")

    # Norm S1
    s1_raw = pl.read_csv(train_s1, separator="\t", quote_char=None, infer_schema_length=10000)
    nc, ac, cc, ic = find_cols(s1_raw)
    s1_raw = s1_raw.filter((pl.col(cc)==country) & pl.col(ic).is_in(list(sampled_ids)))
    s1_recs = norm_records(s1_raw, nc, ac, ic)
    s1_ids = list(s1_recs.keys())
    print(f"    S1: {len(s1_ids)}")
    del s1_raw; gc.collect()

    # Norm pool (full S2+S3 for this country — realistic blocking)
    pool_recs = {}
    for src_path in [train_s2, train_s3]:
        if not src_path: continue
        raw = pl.read_csv(src_path, separator="\t", quote_char=None, infer_schema_length=10000)
        _nc, _ac, _cc, _ic = find_cols(raw)
        raw = raw.filter(pl.col(_cc)==country)
        recs = norm_records(raw, _nc, _ac, _ic)
        pool_recs.update(recs)
        print(f"    Pool += {len(recs)} from {os.path.basename(src_path)}")
        del raw, recs; gc.collect()
    pool_ids = list(pool_recs.keys())
    print(f"    Pool total: {len(pool_ids)}")

    # Block
    print(f"    Blocking ({elapsed():.0f}s)")
    tfidf_pairs = block_tfidf_word(s1_ids, s1_recs, pool_ids, pool_recs)
    gc.collect()
    cands = merge_candidates(tfidf_pairs, s1_ids, pool_ids)
    print(f"    Candidates: {len(cands)}")
    del tfidf_pairs; gc.collect()

    # Recall
    c_truth = {s: m for s, m in truth_map.items() if s in set(s1_ids) and m}
    if c_truth:
        cand_set = defaultdict(set)
        for s1, cid, _, _ in cands: cand_set[s1].add(cid)
        found = total = 0
        for s1, ms in c_truth.items():
            found += len(ms & cand_set.get(s1, set())); total += len(ms)
        print(f"    Recall@{MAX_PER_S1}: {found/max(total,1):.4f} ({found}/{total})")

    # Features
    print(f"    Features ({elapsed():.0f}s)")
    X_rows = []; y_rows = []; s1id_rows = []; cid_rows = []
    for idx, (s1, cid, bsc, rt) in enumerate(cands):
        s1r = s1_recs.get(s1); cr = pool_recs.get(cid)
        if not s1r or not cr: continue
        X_rows.append(pair_features(s1r, cr, bsc, rt))
        y_rows.append(1 if (s1, cid) in gt_pairs else 0)
        s1id_rows.append(s1); cid_rows.append(cid)
        if (idx+1) % 500000 == 0:
            print(f"      {idx+1}/{len(cands)} ({elapsed():.0f}s)")

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.int32)
    print(f"    Features: {X.shape}, pos={y.sum()}, rate={y.mean():.4f}")

    # Save checkpoint
    with open(ckpt_path, "wb") as f:
        pickle.dump({"X": X, "y": y, "s1ids": s1id_rows, "cids": cid_rows}, f)

    all_train_X.append(X); all_train_y.append(y)
    all_train_s1ids.extend(s1id_rows); all_train_cids.extend(cid_rows)

    del s1_recs, pool_recs, s1_ids, pool_ids, cands, X_rows, y_rows, X, y
    gc.collect()

# ============================================================
# PHASE 2: TRAIN MODEL
# ============================================================
print(f"\n{'='*60}")
print(f"PHASE 2: TRAIN MODEL ({elapsed():.0f}s)")

X_train = np.vstack(all_train_X)
y_train = np.concatenate(all_train_y)
groups = np.array(all_train_s1ids)
print(f"  Train set: {X_train.shape}, pos rate: {y_train.mean():.4f}")
del all_train_X, all_train_y; gc.collect()

gkf = GroupKFold(n_splits=N_FOLDS)
oof_probs = np.zeros(len(y_train), dtype=np.float64)
models = []
calibrators = []

for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups)):
    t0 = time.time()
    n_pos_tr = y_train[tr_idx].sum(); n_neg_tr = (1-y_train[tr_idx]).sum()
    print(f"\n  Fold {fold+1}/{N_FOLDS}: train {len(tr_idx)} val {len(va_idx)} (pos {n_pos_tr})")

    dtrain = lgb.Dataset(X_train[tr_idx], y_train[tr_idx], feature_name=FEAT_NAMES)
    dval = lgb.Dataset(X_train[va_idx], y_train[va_idx], feature_name=FEAT_NAMES, reference=dtrain)

    params = {
        "objective": "binary", "metric": "binary_logloss",
        "learning_rate": 0.05, "num_leaves": 63, "max_depth": 7,
        "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 5,
        "scale_pos_weight": float(n_neg_tr / max(n_pos_tr, 1)),
        "verbose": -1, "num_threads": 4, "seed": 42+fold,
    }
    model = lgb.train(params, dtrain, num_boost_round=600,
                      valid_sets=[dval], callbacks=[
                          lgb.early_stopping(30), lgb.log_evaluation(100)])
    raw_p = model.predict(X_train[va_idx])

    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso.fit(raw_p, y_train[va_idx])
    oof_probs[va_idx] = iso.transform(raw_p)

    models.append(model); calibrators.append(iso)

    # Fold F0.5
    va_s1 = [all_train_s1ids[i] for i in va_idx]
    va_cid = [all_train_cids[i] for i in va_idx]
    s1g = defaultdict(lambda: ([], []))
    for i, si in enumerate(va_s1):
        s1g[si][0].append(va_cid[i]); s1g[si][1].append(oof_probs[va_idx[i]])
    f05s = [f05_score(truth_map.get(s1, set()), set(decode_f05(c, p)[0])) for s1, (c, p) in s1g.items()]
    print(f"  Fold {fold+1} F0.5: {np.mean(f05s):.4f} ({time.time()-t0:.0f}s)")

# Overall CV
s1g_all = defaultdict(lambda: ([], []))
for i in range(len(all_train_s1ids)):
    s1g_all[all_train_s1ids[i]][0].append(all_train_cids[i])
    s1g_all[all_train_s1ids[i]][1].append(oof_probs[i])
f05_cv = []
for s1 in set(all_train_s1ids):
    c, p = s1g_all[s1]
    pred, _ = decode_f05(c, p)
    f05_cv.append(f05_score(truth_map.get(s1, set()), set(pred)))
# S1 not in candidates
for s1 in sampled_ids:
    if s1 not in s1g_all:
        f05_cv.append(1.0 if not truth_map.get(s1, set()) else 0.0)
cv_f05 = np.mean(f05_cv)
print(f"\n  Overall CV F0.5: {cv_f05:.4f}")

# Feature importance
fi = np.zeros(len(FEAT_NAMES))
for m in models: fi += m.feature_importance(importance_type='gain') / N_FOLDS
for i in np.argsort(-fi)[:10]:
    print(f"    {FEAT_NAMES[i]}: {fi[i]:.0f}")

del X_train, y_train, oof_probs, groups; gc.collect()

# ============================================================
# PHASE 3: TEST — norm + block + features + score per country
# ============================================================
print(f"\n{'='*60}")
print(f"PHASE 3: TEST ({elapsed():.0f}s)")

test_df = pl.read_csv(test_s1, separator="\t", quote_char=None, infer_schema_length=10000)
nc, ac, cc, ic = find_cols(test_df)
all_test_s1 = set(test_df[ic].to_list())
test_countries = test_df[cc].unique().to_list()
print(f"  Test S1: {len(all_test_s1)}, countries: {test_countries}")
del test_df; gc.collect()

matching = {}  # s1_id -> matched_entity_ids string
candidate_rows = []  # for candidate_pairs.tsv

for country in sorted(test_countries, key=str):
    csafe = str(country).lower().strip().replace(" ","_")
    ckpt_path = f"{CKPT}/test_{csafe}.pkl"

    if os.path.exists(ckpt_path):
        print(f"\n  [{country}] Loading checkpoint...")
        with open(ckpt_path, "rb") as f:
            d = pickle.load(f)
        for s1, mids in d["matching"].items(): matching[s1] = mids
        candidate_rows.extend(d["candidates"])
        continue

    print(f"\n  [{country}] Processing ({elapsed():.0f}s)")

    # Norm S1
    s1_raw = pl.read_csv(test_s1, separator="\t", quote_char=None, infer_schema_length=10000)
    nc, ac, cc, ic = find_cols(s1_raw)
    s1_raw = s1_raw.filter(pl.col(cc)==country)
    s1_recs = norm_records(s1_raw, nc, ac, ic)
    s1_ids = list(s1_recs.keys())
    print(f"    S1: {len(s1_ids)}")
    del s1_raw; gc.collect()

    # Norm pool
    pool_recs = {}
    for src_path in [test_s2, test_s3]:
        if not src_path: continue
        raw = pl.read_csv(src_path, separator="\t", quote_char=None, infer_schema_length=10000)
        _nc, _ac, _cc, _ic = find_cols(raw)
        raw = raw.filter(pl.col(_cc)==country)
        recs = norm_records(raw, _nc, _ac, _ic)
        pool_recs.update(recs)
        print(f"    Pool += {len(recs)} from {os.path.basename(src_path)}")
        del raw, recs; gc.collect()
    pool_ids = list(pool_recs.keys())
    print(f"    Pool total: {len(pool_ids)}")

    # Block
    print(f"    Blocking ({elapsed():.0f}s)")
    tfidf_pairs = block_tfidf_word(s1_ids, s1_recs, pool_ids, pool_recs)
    gc.collect()
    cands = merge_candidates(tfidf_pairs, s1_ids, pool_ids)
    print(f"    Candidates: {len(cands)}")
    del tfidf_pairs; gc.collect()

    # Features + score
    print(f"    Features + scoring ({elapsed():.0f}s)")
    s1_preds = defaultdict(lambda: ([], []))
    country_cand_rows = []

    for idx, (s1, cid, bsc, rt) in enumerate(cands):
        s1r = s1_recs.get(s1); cr = pool_recs.get(cid)
        if not s1r or not cr: continue
        feats = np.array(pair_features(s1r, cr, bsc, rt), dtype=np.float32).reshape(1, -1)
        # Average all fold models
        prob = 0.0
        for model, iso in zip(models, calibrators):
            raw_p = model.predict(feats)[0]
            prob += iso.transform([raw_p])[0]
        prob /= N_FOLDS
        s1_preds[s1][0].append(cid)
        s1_preds[s1][1].append(prob)
        country_cand_rows.append((s1, cid, round(float(prob), 6)))
        if (idx+1) % 200000 == 0:
            print(f"      {idx+1}/{len(cands)} ({elapsed():.0f}s)")

    # Decode
    country_matching = {}
    for s1 in s1_ids:
        if s1 in s1_preds:
            cids, prbs = s1_preds[s1]
            pred, _ = decode_f05(cids, prbs)
            country_matching[s1] = ",".join(pred) if pred else ""
        else:
            country_matching[s1] = ""
    matching.update(country_matching)
    candidate_rows.extend(country_cand_rows)

    n_matched = sum(1 for v in country_matching.values() if v)
    print(f"    Matched: {n_matched}/{len(s1_ids)}")

    # Checkpoint
    with open(ckpt_path, "wb") as f:
        pickle.dump({"matching": country_matching, "candidates": country_cand_rows}, f)

    del s1_recs, pool_recs, s1_ids, pool_ids, cands, s1_preds, country_cand_rows
    gc.collect()

# S1s with no candidates -> empty prediction
for s1 in all_test_s1:
    if s1 not in matching:
        matching[s1] = ""

# ============================================================
# PHASE 4: WRITE SUBMISSION
# ============================================================
print(f"\n{'='*60}")
print(f"PHASE 4: SUBMISSION ({elapsed():.0f}s)")

# matching_results.tsv
match_rows = [{"source1_entity_id": k, "matched_entity_ids": v} for k, v in matching.items()]
pl.DataFrame(match_rows).write_csv(f"{OUT}/matching_results.tsv", separator="\t")
print(f"  matching_results.tsv: {len(match_rows)} rows")

# candidate_pairs.tsv
cand_rows_df = pl.DataFrame({
    "source1_entity_id": [r[0] for r in candidate_rows],
    "candidate_entity_id": [r[1] for r in candidate_rows],
    "confidence_score": [r[2] for r in candidate_rows],
})
cand_rows_df.write_csv(f"{OUT}/candidate_pairs.tsv", separator="\t")
print(f"  candidate_pairs.tsv: {len(cand_rows_df)} rows")

n_matched = sum(1 for v in matching.values() if v)
metrics = {
    "cv_f05": round(cv_f05, 4),
    "n_test_s1": len(matching),
    "n_matched": n_matched,
    "n_candidates": len(candidate_rows),
    "runtime_seconds": round(elapsed(), 1),
}
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nDONE in {elapsed():.0f}s ({elapsed()/3600:.1f}h)")
print(json.dumps(metrics, indent=2))
print("\nOutput files:")
for fn in sorted(os.listdir(OUT)):
    fp = os.path.join(OUT, fn)
    if os.path.isfile(fp):
        print(f"  {fn}: {os.path.getsize(fp)/1e6:.1f} MB")
