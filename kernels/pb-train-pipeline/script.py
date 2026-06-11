"""
pb-train-pipeline v2: Complete train-side pipeline in one kernel.
Reads raw TSVs -> normalises -> blocks -> computes features -> saves with labels.
Processes one country at a time for memory safety.
v2: reduced blocking params + chunked feature writing to avoid OOM.
"""
import os, sys, json, time, re, gc, unicodedata
from collections import defaultdict
from math import log

os.system("pip install -q polars cleanco rapidfuzz sparse_dot_topn scikit-learn rank_bm25")

import polars as pl
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import awesome_cossim_topn
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein, JaroWinkler

START = time.time()
OUT = "/kaggle/working"
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)

# Blocking parameters — tuned to keep memory under 30GB
TFIDF_TOP_K = 20
TFIDF_THRESHOLD = 0.05
EXACT_TOP_K = 10
MAX_PER_S1 = 30
FEAT_CHUNK = 500000  # write features in batches of 500K rows

def elapsed():
    return time.time() - START

# ============================================================
# NORMALISATION
# ============================================================
ADDR_ABBREVS = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "ln": "lane", "dr": "drive", "ct": "court", "cir": "circle",
    "pl": "place", "sq": "square", "hwy": "highway", "pkwy": "parkway",
    "nr": "near", "opp": "opposite", "apt": "apartment",
    "av": "avenue", "bd": "boulevard", "r": "rue", "imp": "impasse",
    "all": "allee", "fg": "faubourg", "fbg": "faubourg",
    "ch": "chemin", "rte": "route", "crs": "cours",
}
_ABBREV_PAT = re.compile(r'\b(' + '|'.join(re.escape(k) for k in sorted(ADDR_ABBREVS, key=len, reverse=True)) + r')\b')
_POSTAL_RE = re.compile(r'\b(\d{6})\b|\b(\d{5}(?:-\d{4})?)\b|\b(\d{3}\s\d{3})\b')
_HOUSE_RE = re.compile(r'^(\d+[a-z]?)\b')
_JUNK_RE = re.compile(r'<<|>>|unit\s+unit', re.IGNORECASE)
_LANDMARK_RE = re.compile(r'\b(near|opp|opposite|behind|beside|next\s+to)\s+.*$', re.IGNORECASE)

try:
    from cleanco import basename
except ImportError:
    def basename(n): return n

def strip_accents(t):
    """Remove combining marks via NFKD."""
    return ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c))

def norm_text(t):
    """Base normalisation."""
    if not t: return ""
    t = strip_accents(str(t)).casefold().replace('&', ' and ')
    t = _JUNK_RE.sub(' ', t)
    t = re.sub(r'[^\w\s\-]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def norm_name(n):
    """Normalise name, return (name_norm, legal_form)."""
    if not n: return "", ""
    nm = norm_text(n)
    s = basename(nm)
    lf = nm.replace(s, "").strip() if s != nm else ""
    return s.strip(), lf

def norm_addr(a):
    """Normalise address, return (addr_norm, postal, house_num, city)."""
    if not a: return "", "", "", ""
    nm = norm_text(a)
    nm = _LANDMARK_RE.sub('', nm).strip()
    nm = _ABBREV_PAT.sub(lambda m: ADDR_ABBREVS[m.group(0)], nm)
    pc = ""
    m = _POSTAL_RE.search(nm)
    if m: pc = (m.group(1) or m.group(2) or m.group(3) or "").replace(" ", "")
    hn = ""
    m = _HOUSE_RE.search(nm)
    if m: hn = m.group(1)
    toks = nm.split()
    ct = toks[-1] if toks else ""
    return nm, pc, hn, ct

def sorted_tokens(t):
    """Sort tokens alphabetically."""
    return " ".join(sorted(t.split())) if t else ""

def normalise_df(df, name_col, addr_col):
    """Normalise a polars DataFrame, return with new columns."""
    names = df[name_col].to_list()
    addrs = df[addr_col].to_list() if addr_col and addr_col in df.columns else [""] * len(df)
    nr, nn, ns, lf, an, as_, pc, hn, ct = [], [], [], [], [], [], [], [], []
    for i in range(len(names)):
        n = names[i] if names[i] is not None else ""
        a = addrs[i] if addrs[i] is not None else ""
        _nr = norm_text(n); _nn, _lf = norm_name(n)
        nr.append(_nr); nn.append(_nn); ns.append(sorted_tokens(_nn)); lf.append(_lf)
        _an, _pc, _hn, _ct = norm_addr(a)
        an.append(_an); as_.append(sorted_tokens(_an)); pc.append(_pc); hn.append(_hn); ct.append(_ct)
        if (i+1) % 500000 == 0:
            print(f"    norm {i+1}/{len(names)} ({elapsed():.0f}s)")
    return df.with_columns([
        pl.Series("name_raw", nr), pl.Series("name_norm", nn), pl.Series("name_sorted", ns),
        pl.Series("legal_form", lf), pl.Series("addr_norm", an), pl.Series("addr_sorted", as_),
        pl.Series("postal_code", pc), pl.Series("house_number", hn), pl.Series("city_token", ct),
    ])

# ============================================================
# BLOCKING
# ============================================================
def block_tfidf(s1_names, pool_names, top_k=TFIDF_TOP_K):
    """TF-IDF char n-gram blocking via sparse_dot_topn."""
    print(f"  TF-IDF blocking ({len(s1_names)} x {len(pool_names)}, top_k={top_k}, thr={TFIDF_THRESHOLD})...")
    t0 = time.time()
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=200000, sublinear_tf=True)
    pool_tf = vec.fit_transform(pool_names)
    print(f"    Pool vectorised in {time.time()-t0:.0f}s")
    results = []
    chunk = 50000
    for s in range(0, len(s1_names), chunk):
        e = min(s + chunk, len(s1_names))
        s1_tf = vec.transform(s1_names[s:e])
        res = awesome_cossim_topn(s1_tf, pool_tf.T, top_k, TFIDF_THRESHOLD, use_threads=True, n_jobs=4)
        cx = res.tocoo()
        for i, j, v in zip(cx.row, cx.col, cx.data):
            results.append((s + i, j, float(v)))
        del s1_tf, res; gc.collect()
        if e % 100000 == 0 or e == len(s1_names):
            print(f"    {e}/{len(s1_names)} ({elapsed():.0f}s)")
    del pool_tf, vec; gc.collect()
    print(f"    TF-IDF done: {len(results)} pairs ({time.time()-t0:.0f}s)")
    return results

def block_exact_key(s1_df, pool_df, top_k=EXACT_TOP_K):
    """Exact key blocking on (house_number, first_street, city)."""
    print(f"  Exact key blocking...")
    t0 = time.time()
    key_to_pool = defaultdict(list)
    p_hn = pool_df["house_number"].to_list()
    p_ct = pool_df["city_token"].to_list()
    p_ad = pool_df["addr_norm"].to_list()
    p_nm = pool_df["name_norm"].to_list()
    for i in range(len(pool_df)):
        hn = p_hn[i] or ""; ct = p_ct[i] or ""; ad = p_ad[i] or ""
        fs = ""
        for t in ad.split():
            if t != hn and len(t) > 1: fs = t; break
        key = f"{hn}|{fs}|{ct}"
        if key != "||": key_to_pool[key].append(i)
    print(f"    {len(key_to_pool)} keys built")
    s_hn = s1_df["house_number"].to_list()
    s_ct = s1_df["city_token"].to_list()
    s_ad = s1_df["addr_norm"].to_list()
    s_nm = s1_df["name_norm"].to_list()
    results = []
    for idx in range(len(s1_df)):
        hn = s_hn[idx] or ""; ct = s_ct[idx] or ""; ad = s_ad[idx] or ""
        fs = ""
        for t in ad.split():
            if t != hn and len(t) > 1: fs = t; break
        key = f"{hn}|{fs}|{ct}"
        if key in key_to_pool:
            sn = s_nm[idx] or ""; st = set(sn.split()) if sn else set()
            scored = []
            for pi in key_to_pool[key]:
                pn = p_nm[pi] or ""; pt = set(pn.split()) if pn else set()
                inter = len(st & pt); union = len(st | pt)
                scored.append((pi, inter/union if union else 0))
            scored.sort(key=lambda x: -x[1])
            for pi, sc in scored[:top_k]:
                results.append((idx, pi, sc))
    print(f"    Exact key done: {len(results)} pairs ({time.time()-t0:.0f}s)")
    return results

def union_candidates(route_a, route_c, s1_ids, pool_ids, max_per_s1=MAX_PER_S1):
    """Union blocking routes, cap per S1."""
    pair_map = {}
    for si, pi, sc in route_a:
        k = (si, pi)
        if k not in pair_map: pair_map[k] = [0, 0, 0]
        pair_map[k][0] |= 1; pair_map[k][1] = max(pair_map[k][1], sc)
    for si, pi, sc in route_c:
        k = (si, pi)
        if k not in pair_map: pair_map[k] = [0, 0, 0]
        pair_map[k][0] |= 4; pair_map[k][2] = max(pair_map[k][2], sc)
    s1_cands = defaultdict(list)
    for (si, pi), (routes, sa, sc) in pair_map.items():
        best = max(sa, sc)
        s1_cands[si].append((pi, routes, sa, sc, best))
    rows = []
    for si, cands in s1_cands.items():
        cands.sort(key=lambda x: -x[4])
        for pi, routes, sa, sc, best in cands[:max_per_s1]:
            rows.append((s1_ids[si], pool_ids[pi], routes, round(sa,4), round(sc,4), round(best,4)))
    del pair_map, s1_cands; gc.collect()
    return pl.DataFrame({"s1_id": [r[0] for r in rows], "cand_id": [r[1] for r in rows],
                          "route_bitmask": [r[2] for r in rows], "score_tfidf": [r[3] for r in rows],
                          "score_exact": [r[4] for r in rows], "best_route_score": [r[5] for r in rows]})

# ============================================================
# FEATURES
# ============================================================
def safe_ratio(a, b):
    return a / b if b > 0 else 0.0

def compute_idf(texts):
    """IDF weights from corpus (unsupervised)."""
    df = defaultdict(int)
    for t in texts:
        if t:
            for tok in set(t.split()): df[tok] += 1
    n = len(texts)
    return {tok: log(n/(c+1)) for tok, c in df.items()}

def compute_pair_features(s1, c, idf):
    """Compute features for one (S1, candidate) pair."""
    f = {}
    for v in ["name_raw", "name_norm", "name_sorted"]:
        a = s1.get(v,"") or ""; b = c.get(v,"") or ""
        f[f"{v}_lev"] = Levenshtein.normalized_similarity(a, b)
        f[f"{v}_jw"] = JaroWinkler.similarity(a, b)
        f[f"{v}_tsr"] = fuzz.token_set_ratio(a, b) / 100.0
        f[f"{v}_pr"] = fuzz.partial_ratio(a, b) / 100.0
    for v in ["addr_norm", "addr_sorted"]:
        a = s1.get(v,"") or ""; b = c.get(v,"") or ""
        f[f"{v}_lev"] = Levenshtein.normalized_similarity(a, b)
        f[f"{v}_jw"] = JaroWinkler.similarity(a, b)
        f[f"{v}_tsr"] = fuzz.token_set_ratio(a, b) / 100.0
    s1c = f"{s1.get('name_norm','')} {s1.get('addr_norm','')}".strip()
    cc = f"{c.get('name_norm','')} {c.get('addr_norm','')}".strip()
    f["combined_lev"] = Levenshtein.normalized_similarity(s1c, cc)
    f["combined_tsr"] = fuzz.token_set_ratio(s1c, cc) / 100.0
    s1pc = s1.get("postal_code","") or ""; cpc = c.get("postal_code","") or ""
    f["pc_eq"] = float(s1pc == cpc and s1pc != "")
    f["pc_pfx3"] = float(s1pc[:3] == cpc[:3] and len(s1pc)>=3 and len(cpc)>=3)
    f["pc_miss"] = float(s1pc=="" or cpc=="")
    s1hn = s1.get("house_number","") or ""; chn = c.get("house_number","") or ""
    f["hn_eq"] = float(s1hn == chn and s1hn != "")
    f["hn_miss"] = float(s1hn=="" or chn=="")
    s1ct = s1.get("city_token","") or ""; cct = c.get("city_token","") or ""
    f["city_eq"] = float(s1ct == cct and s1ct != "")
    s1lf = s1.get("legal_form","") or ""; clf = c.get("legal_form","") or ""
    f["lf_eq"] = float(s1lf == clf and s1lf != "")
    f["lf_both_miss"] = float(s1lf=="" and clf=="")
    s1n = s1.get("name_norm","") or ""; cn = c.get("name_norm","") or ""
    st = set(s1n.split()) if s1n else set(); ct2 = set(cn.split()) if cn else set()
    ov = st & ct2
    f["idf_overlap"] = sum(idf.get(t,0) for t in ov) if ov else 0
    all_idfs = sorted([idf.get(t,0) for t in (st|ct2)]) if (st|ct2) else [0]
    med = all_idfs[len(all_idfs)//2]
    f["rare_tok_ov"] = sum(1 for t in ov if idf.get(t,0)>med) if ov else 0
    f["common_tok_ov"] = sum(1 for t in ov if idf.get(t,0)<=med) if ov else 0
    inter = len(st & ct2)
    f["tok_contain_s1"] = safe_ratio(inter, len(st))
    f["tok_contain_c"] = safe_ratio(inter, len(ct2))
    f["name_len_ratio"] = safe_ratio(min(len(s1n),len(cn)), max(len(s1n),len(cn)))
    s1a = s1.get("addr_norm","") or ""; ca = c.get("addr_norm","") or ""
    f["addr_len_ratio"] = safe_ratio(min(len(s1a),len(ca)), max(len(s1a),len(ca)))
    return f

def add_s1_aggs(df):
    """Add per-S1 aggregate features."""
    sc = "name_norm_lev"
    if sc not in df.columns: return df
    aggs = df.group_by("s1_id").agg([
        pl.col(sc).max().alias("s1_max"), pl.col(sc).mean().alias("s1_mean"),
        pl.col(sc).std().alias("s1_std"), pl.len().alias("s1_ncands"),
        (pl.col(sc) > 0.5).sum().alias("s1_n05"), (pl.col(sc) > 0.3).sum().alias("s1_n03"),
    ])
    df = df.join(aggs, on="s1_id", how="left")
    df = df.with_columns([
        pl.col(sc).rank("dense", descending=True).over("s1_id").alias("rank_in_s1"),
        (pl.col(sc) - pl.col("s1_max")).alias("sc_minus_best"),
        (pl.col(sc) / pl.col("s1_max").clip(lower_bound=0.001)).alias("sc_ratio_best"),
    ])
    sb = df.filter(pl.col("rank_in_s1")==2).select("s1_id", pl.col(sc).alias("s1_2nd"))
    df = df.join(sb, on="s1_id", how="left")
    df = df.with_columns((pl.col(sc) - pl.col("s1_2nd").fill_null(0)).alias("sc_minus_2nd"))
    return df

def compute_features_chunked(candidates, s1_dict, pool_dict, idf, feat_path, gt_pairs=None):
    """Compute features in chunks and write to parquet to avoid OOM."""
    c_s1 = candidates["s1_id"].to_list()
    c_cid = candidates["cand_id"].to_list()
    c_rt = candidates["route_bitmask"].to_list()
    c_st = candidates["score_tfidf"].to_list()
    c_se = candidates["score_exact"].to_list()
    total = len(c_s1)
    chunk_files = []
    chunk_idx = 0
    n_pos = 0

    for start in range(0, total, FEAT_CHUNK):
        end = min(start + FEAT_CHUNK, total)
        feat_rows = []
        for idx in range(start, end):
            s1r = s1_dict.get(c_s1[idx]); cr = pool_dict.get(c_cid[idx])
            if s1r is None or cr is None: continue
            feats = compute_pair_features(s1r, cr, idf)
            feats["s1_id"] = c_s1[idx]; feats["cand_id"] = c_cid[idx]
            feats["route_count"] = bin(c_rt[idx]).count("1")
            feats["block_tfidf"] = c_st[idx]; feats["block_exact"] = c_se[idx]
            if gt_pairs is not None:
                label = 1 if (c_s1[idx], c_cid[idx]) in gt_pairs else 0
                feats["label"] = label
                n_pos += label
            feat_rows.append(feats)
        chunk_df = pl.DataFrame(feat_rows)
        chunk_path = f"{feat_path}.chunk{chunk_idx}"
        chunk_df.write_parquet(chunk_path)
        chunk_files.append(chunk_path)
        print(f"    chunk {chunk_idx}: {len(chunk_df)} rows written ({elapsed():.0f}s)")
        del feat_rows, chunk_df; gc.collect()
        chunk_idx += 1

    # Combine chunks
    print(f"    Combining {len(chunk_files)} chunks...")
    combined = pl.concat([pl.read_parquet(cf) for cf in chunk_files])
    combined = add_s1_aggs(combined)
    combined.write_parquet(feat_path)
    for cf in chunk_files:
        os.remove(cf)
    size_mb = os.path.getsize(feat_path) / 1e6
    print(f"    Saved {feat_path}: {len(combined)} rows, {size_mb:.1f} MB")
    n_rows = len(combined)
    del combined; gc.collect()
    return n_rows, n_pos

# ============================================================
# DISCOVER DATA
# ============================================================
def find_tsvs():
    tsvs = {}
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.endswith('.tsv'): tsvs[f] = os.path.join(root, f)
    return tsvs

def parse_name(fname):
    fl = fname.lower().replace("-","_")
    split = "train" if "train" in fl else "test"
    if "ground" in fl or "truth" in fl: return split, "ground_truth"
    for p, l in [("source1","source1"),("source_1","source1"),("source2","source2"),
                 ("source_2","source2"),("source3","source3"),("source_3","source3")]:
        if p in fl: return split, l
    return split, "unknown"

tsvs = find_tsvs()
print(f"TSVs: {list(tsvs.keys())}")

train_src = {}; gt_path = None
for fname, fpath in tsvs.items():
    sp, src = parse_name(fname)
    if sp == "train":
        if src == "ground_truth": gt_path = fpath
        elif src != "unknown": train_src[src] = fpath

print(f"Train: {train_src}")
print(f"GT: {gt_path}")

# ============================================================
# PARSE GROUND TRUTH
# ============================================================
gt = pl.read_csv(gt_path, separator="\t", quote_char=None, infer_schema_length=10000)
gt_s1_col = gt.columns[0]; gt_match_col = gt.columns[1]
print(f"GT: {gt.shape}, cols={gt.columns}")
print(gt.head(5))

truth_map = {}
for row in gt.iter_rows(named=True):
    s1 = row[gt_s1_col]
    ms = str(row[gt_match_col]) if row[gt_match_col] is not None else ""
    if ms and ms not in ("None","nan",""):
        for sep in [",", "|", "\t"]:
            if sep in ms:
                truth_map[s1] = {m.strip() for m in ms.split(sep) if m.strip()}; break
        else:
            truth_map[s1] = {ms.strip()} if ms.strip() else set()
    else:
        truth_map[s1] = set()

n_match = sum(1 for v in truth_map.values() if v)
print(f"GT: {n_match} with matches, {len(truth_map)-n_match} empty")
del gt; gc.collect()

# Save gt as parquet for model kernel
gt_rows = [{"s1_id": k, "matches": ",".join(v)} for k, v in truth_map.items()]
pl.DataFrame(gt_rows).write_parquet(f"{OUT}/train_truth.parquet")
del gt_rows; gc.collect()

# Build gt_pairs set for labelling
gt_pairs = set()
for s1_id, matches in truth_map.items():
    for m in matches:
        gt_pairs.add((s1_id, m))
print(f"GT pairs: {len(gt_pairs)}")

# ============================================================
# MAIN: PER COUNTRY
# ============================================================
def find_cols(df):
    """Find name, address, country, id columns."""
    nc = ac = cc = ic = None
    for c in df.columns:
        cl = c.lower()
        if "name" in cl and nc is None: nc = c
        if "address" in cl or "addr" in cl: ac = c
        if "country" in cl: cc = c
        if "entity_id" in cl: ic = c
    return nc, ac, cc, ic

all_metrics = {}

# Read S1 header to find countries
s1_full = pl.read_csv(train_src["source1"], separator="\t", quote_char=None, infer_schema_length=10000)
nc, ac, cc, ic = find_cols(s1_full)
countries = s1_full[cc].unique().to_list()
print(f"\nCountries: {countries}")
del s1_full; gc.collect()

for country in sorted(countries, key=str):
    country_safe = str(country).lower().strip().replace(" ","_")
    feat_path = f"{OUT}/features_train_{country_safe}.parquet"

    if os.path.exists(feat_path):
        print(f"\n=== {country}: already done, skipping ===")
        continue

    print(f"\n{'='*60}")
    print(f"COUNTRY: {country} ({elapsed():.0f}s)")

    # --- NORMALISE S1 ---
    print(f"  Loading & normalising S1...")
    s1_raw = pl.read_csv(train_src["source1"], separator="\t", quote_char=None, infer_schema_length=10000)
    nc, ac, cc, ic = find_cols(s1_raw)
    s1_raw = s1_raw.filter(pl.col(cc) == country)
    s1 = normalise_df(s1_raw, nc, ac)
    s1_ids = s1[ic].to_list()
    print(f"  S1: {len(s1)} rows")
    del s1_raw; gc.collect()

    # --- NORMALISE POOL (S2+S3) ---
    pool_dfs = []
    pool_id_col = None
    for src_name in ["source2", "source3"]:
        if src_name not in train_src: continue
        print(f"  Loading & normalising {src_name}...")
        raw = pl.read_csv(train_src[src_name], separator="\t", quote_char=None, infer_schema_length=10000)
        _nc, _ac, _cc, _ic = find_cols(raw)
        raw = raw.filter(pl.col(_cc) == country)
        normed = normalise_df(raw, _nc, _ac)
        if pool_id_col is None: pool_id_col = _ic
        pool_dfs.append(normed)
        print(f"    {src_name}: {len(normed)} rows")
        del raw; gc.collect()

    pool = pl.concat(pool_dfs)
    pool_ids = pool[pool_id_col].to_list()
    print(f"  Pool: {len(pool)} rows total")
    del pool_dfs; gc.collect()

    # --- BLOCKING ---
    print(f"  BLOCKING ({elapsed():.0f}s)")
    s1_names = s1["name_norm"].fill_null("").to_list()
    pool_names = pool["name_norm"].fill_null("").to_list()

    route_a = block_tfidf(s1_names, pool_names)
    gc.collect()

    route_c = block_exact_key(s1, pool)
    gc.collect()

    candidates = union_candidates(route_a, route_c, s1_ids, pool_ids)
    print(f"  Candidates: {len(candidates)} pairs, {candidates['s1_id'].n_unique()} S1s")
    del route_a, route_c, s1_names, pool_names; gc.collect()

    # Recall evaluation
    country_truth = {s: m for s, m in truth_map.items() if s in set(s1_ids) and m}
    if country_truth:
        cand_map = defaultdict(set)
        for r in candidates.iter_rows(named=True):
            cand_map[r["s1_id"]].add(r["cand_id"])
        found = total = 0
        for s1_id, matches in country_truth.items():
            found += len(matches & cand_map.get(s1_id, set()))
            total += len(matches)
        recall = found / max(total, 1)
        print(f"  Recall@{MAX_PER_S1}: {recall:.4f} ({found}/{total})")
        all_metrics[country_safe] = {"recall": round(recall, 4), "n_cands": len(candidates)}

    # --- FEATURES (chunked to avoid OOM) ---
    print(f"  FEATURES ({elapsed():.0f}s)")
    cols_keep = ["name_raw","name_norm","name_sorted","legal_form",
                 "addr_norm","addr_sorted","postal_code","house_number","city_token"]
    s1_dict = {}
    for row in s1.iter_rows(named=True):
        s1_dict[row[ic]] = {c: row.get(c,"") for c in cols_keep}
    pool_dict = {}
    for row in pool.iter_rows(named=True):
        pool_dict[row[pool_id_col]] = {c: row.get(c,"") for c in cols_keep}
    idf = compute_idf(pool["name_norm"].fill_null("").to_list())
    del s1, pool; gc.collect()

    n_rows, n_pos = compute_features_chunked(candidates, s1_dict, pool_dict, idf, feat_path, gt_pairs=gt_pairs)

    all_metrics[country_safe] = all_metrics.get(country_safe, {})
    all_metrics[country_safe].update({
        "n_pairs": n_rows, "n_pos": n_pos,
        "pos_rate": round(n_pos/max(n_rows,1),4),
    })

    del s1_dict, pool_dict, candidates, idf
    gc.collect()

all_metrics["runtime_seconds"] = round(elapsed(), 1)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)

print(f"\n{'='*60}")
print(f"Train pipeline done in {elapsed():.0f}s")
print(json.dumps(all_metrics, indent=2, default=str))

print("\nOutput files:")
for f in sorted(os.listdir(OUT)):
    if f.endswith(('.parquet','.json')):
        print(f"  {f}: {os.path.getsize(f'{OUT}/{f}')/1e6:.1f} MB")
