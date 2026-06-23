"""sib-eda: do generated decoy "branches" have SIBLINGS inside an S1's candidate neighbourhood?

For a sample of S1 entities we take the neighbourhood N(s) = union of s's candidates in Jivansh's
three blocking routes (TF-IDF top 15, dense top 15, reverse dense top 2, as in ber-decdup), compare
every candidate with every other candidate of the same S1, and derive unsupervised group-level
features (sibling counts, shared added words, shared shifted house numbers, connected components).
On the HARD set (name similarity to s >= 0.93) we report how well they separate true matches from
decoys, check that the same structure exists on the test split, and measure the incremental value
of the features in a small grouped-CV XGBoost.

No label is used to compute any sibling feature; country is used only for sampling and reporting.
Normalised records and candidates are his cached files (read-only); FR_EQUIV and read_ground_truth
come from his src/ber package.
"""
import glob
import json
import os
import time

import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

CAPS = {"tok": 15, "dense": 15, "rdense": 2}          # ber-decdup recipe
THRS = (0.85, 0.90, 0.95)                             # sibling similarity thresholds
T_GRAPH = 0.90                                        # threshold for sibling sets and components
HARD_MIN = 93                                         # name_core token_set_ratio to s (EXPERIMENTS "decoy signature")
SIB_FEATS = ["n_sib85", "n_sib90", "n_sib95", "n_sib_extra", "sib_hn_agree", "comp_size", "main_size",
             "is_main", "comp_extra_consistency"]
EXTRA_FEATS = ["comp_s_sim_max"]                      # diagnostic extra, reported separately
T0 = time.time()


def log(*a):
    """Timestamped progress line (seconds since start)."""
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def find(root, name):
    """Return the first file called `name` anywhere under `root` (Kaggle mounts kernel outputs at varying depths)."""
    hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def stratified_sample(country, n, seed):
    """Row indices of a country-stratified random sample of ~n S1 rows (same sampling rate in every country)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(country)
    rate = min(1.0, n / len(c))
    out = []
    for k in np.unique(c):
        idx = np.where(c == k)[0]
        out.append(rng.choice(idx, size=int(round(len(idx) * rate)), replace=False))
    return np.sort(np.concatenate(out)).astype(np.int32)


def load_neighbourhoods(root, split, qi_sample):
    """Union of the three routes for the sampled S1 rows, with his per-route rank caps. Returns (qi, ci) sorted by qi."""
    keep = pl.Series(qi_sample).cast(pl.Int32).implode()
    parts = []
    for fname, rk, cap in [(f"{split}_cand.parquet", "tok_rank", CAPS["tok"]),
                           (f"{split}_dense.parquet", "dense_rank", CAPS["dense"]),
                           (f"{split}_dense_rev.parquet", "rdense_rank", CAPS["rdense"])]:
        try:
            p = find(root, fname)
        except FileNotFoundError:
            log("MISSING", fname, "- route skipped")
            continue
        parts.append(pl.scan_parquet(p).filter(pl.col("qi").cast(pl.Int32).is_in(keep) & (pl.col(rk) <= cap))
                     .select(pl.col("qi").cast(pl.Int32), pl.col("ci").cast(pl.Int32)).collect())
        log(split, fname, parts[-1].height, "pairs")
    return pl.concat(parts).unique().sort("qi", "ci")


def canon_tokens(col, fr2en):
    """Token list of a name_core column with French qualifier words mapped to their English key (his FR_EQUIV)."""
    return (pl.col(col).str.split(" ").list.eval(pl.element().filter(pl.element() != "")
                                                  .replace(fr2en)).list.unique())


def build_nodes(root, split, n_sample, seed, fr2en):
    """One row per (sampled S1, candidate): strings, s-c similarities and the canonical added-word set."""
    s1 = pl.read_parquet(find(root, f"{split}_s1n.parquet"), columns=["entity_id", "country", "name_core", "addr_clean", "addr_nums"])
    qs = stratified_sample(s1["country"].to_numpy(), n_sample, seed)
    nb = load_neighbourhoods(root, split, qs)
    s23 = pl.read_parquet(find(root, f"{split}_s23n.parquet"), columns=["entity_id", "name_core", "addr_clean", "addr_nums"])
    d = make_nodes(s1, s23, nb, fr2en)
    log(split, "nodes", d.height, "S1", d["qi"].n_unique(), "per S1", round(d.height / max(d["qi"].n_unique(), 1), 1))
    return d


def make_nodes(s1, s23, nb, fr2en):
    """Node table for neighbourhood pairs nb (qi, ci sorted by qi) given normalised S1 / S2S3 frames."""
    num0 = pl.col("addr_nums").str.split(" ").list.first().fill_null("")
    if "num0" not in s1.columns:          # first house number (his num0); callers may precompute it once
        s1 = s1.with_columns(num0.alias("num0"))
    if "num0" not in s23.columns:
        s23 = s23.with_columns(num0.alias("num0"))
    a = s1[nb["qi"].to_numpy()]
    b = s23[nb["ci"].to_numpy()]
    d = pl.DataFrame({"qi": nb["qi"], "ci": nb["ci"], "s1": a["entity_id"], "m": b["entity_id"], "country": a["country"],
                      "s_name": a["name_core"], "c_name": b["name_core"], "s_addr": a["addr_clean"], "c_addr": b["addr_clean"],
                      "s_num0": a["num0"], "c_num0": b["num0"]})
    del s23, a, b
    d = d.with_columns(canon_tokens("s_name", fr2en).alias("s_tok"), canon_tokens("c_name", fr2en).alias("c_tok"))
    d = d.with_columns(pl.col("c_tok").list.set_difference("s_tok").alias("extra"),
                       pl.col("s_tok").list.set_difference("c_tok").alias("missing"))
    d = d.with_columns(pl.col("extra").list.len().alias("n_extra"), pl.col("missing").list.len().alias("n_missing"))
    sn, cn, sa, ca = (d[c].to_list() for c in ["s_name", "c_name", "s_addr", "c_addr"])
    empty = (d["c_addr"] == "").to_numpy() | (d["s_addr"] == "").to_numpy()
    f = {"n_tset": cpdist(sn, cn, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32),
         "n_ratio": cpdist(sn, cn, scorer=fuzz.ratio, workers=-1, dtype=np.float32),
         "a_tset": np.where(empty, -1, cpdist(sa, ca, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)),
         "a_ratio": np.where(empty, -1, cpdist(sa, ca, scorer=fuzz.ratio, workers=-1, dtype=np.float32))}
    del sn, cn, sa, ca
    ns = d["s_num0"].str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
    nc = d["c_num0"].str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
    no_num = ((d["s_num0"] == "") | (d["c_num0"] == "")).to_numpy()
    diff = nc - ns
    f["num_first_eq"] = np.where(no_num, -1, (d["s_num0"] == d["c_num0"]).to_numpy().astype(np.float32))
    f["num_first_signed"] = np.where(np.isnan(diff), np.nan, np.sign(diff) * np.log1p(np.abs(diff)))
    # s-c similarity on the same scale as the candidate-candidate similarity below (for the extra diagnostic)
    f["s_sim"] = np.where(empty, f["n_tset"], (f["n_tset"] + f["a_tset"]) / 2) / 100
    d = d.with_columns([pl.Series(k, np.asarray(v, dtype=np.float32)) for k, v in f.items()])
    return d.with_columns((pl.col("n_tset") >= HARD_MIN).alias("hard"))


def intra_pairs(qi):
    """All unordered candidate pairs (i < j) inside each S1 neighbourhood, as row-index arrays.
    qi must be sorted; pairs are generated per group size with broadcasting (no Python loop over S1)."""
    starts = np.r_[0, np.flatnonzero(np.diff(qi)) + 1]
    sizes = np.diff(np.r_[starts, len(qi)])
    I, J = [], []
    for k in np.unique(sizes):
        if k < 2:
            continue
        g = starts[sizes == k]
        iu, ju = np.triu_indices(k, 1)
        I.append((g[:, None] + iu[None, :]).ravel())
        J.append((g[:, None] + ju[None, :]).ravel())
    if not I:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(I).astype(np.int64), np.concatenate(J).astype(np.int64)


def pair_sim(d, I, J, chunk=3_000_000):
    """Candidate-candidate similarity: mean of name_core and addr_clean token_set_ratio (name only if an address
    is empty), in [0, 1]. Also returns whether the two candidates share an added word / a shifted house number."""
    nm, ad = d["c_name"], d["c_addr"]
    ex, n0, s0 = d["extra"], d["c_num0"], d["s_num0"]
    sim = np.empty(len(I), np.float32)
    share_extra = np.empty(len(I), bool)
    hn_agree = np.empty(len(I), bool)
    for s in range(0, len(I), chunk):
        i, j = pl.Series(I[s:s + chunk]), pl.Series(J[s:s + chunk])
        n = cpdist(nm.gather(i).to_list(), nm.gather(j).to_list(), scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        ai, aj = ad.gather(i), ad.gather(j)
        av = cpdist(ai.to_list(), aj.to_list(), scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
        emp = ((ai == "") | (aj == "")).to_numpy()
        sim[s:s + chunk] = np.where(emp, n, (n + av) / 2) / 100
        share_extra[s:s + chunk] = (pl.DataFrame({"a": ex.gather(i), "b": ex.gather(j)})
                                    .select(pl.col("a").list.set_intersection("b").list.len() > 0).to_series().to_numpy())
        ni, nj, si = n0.gather(i), n0.gather(j), s0.gather(i)     # same S1 for i and j
        hn_agree[s:s + chunk] = ((ni == nj) & (ni != "") & (ni != si)).to_numpy()
    return sim, share_extra, hn_agree


def sibling_features(d):
    """Unsupervised group-level features for every node (candidate) of every sampled neighbourhood."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = d.height
    qi = d["qi"].to_numpy()
    I, J = intra_pairs(qi)
    log("intra-neighbourhood pairs", len(I))
    sim, share_extra, hn_agree = pair_sim(d, I, J)
    out = {}

    def deg(mask):
        """Per-node count of pairs satisfying mask (each pair counts for both ends)."""
        return (np.bincount(I[mask], minlength=N) + np.bincount(J[mask], minlength=N)).astype(np.float32)
    for t in THRS:
        out[f"n_sib{int(round(t * 100))}"] = deg(sim >= t)
    e = sim >= T_GRAPH
    out["n_sib_extra"] = deg(e & share_extra)
    out["sib_hn_agree"] = deg(e & hn_agree)
    g = coo_matrix((np.ones(e.sum(), np.int8), (I[e], J[e])), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    comp_size = np.bincount(lab)[lab].astype(np.float32)
    out["comp_size"] = comp_size
    # main component per S1: the largest component that contains a candidate with no added word
    empty_extra = (d["n_extra"] == 0).to_numpy()
    c = pl.DataFrame({"qi": qi, "lab": lab, "emp": empty_extra, "ssim": d["s_sim"].to_numpy()})
    comps = c.group_by("qi", "lab").agg(pl.len().alias("size"), pl.col("emp").any().alias("has_emp"),
                                        pl.col("ssim").max().alias("ssim_max"))
    main = (comps.filter("has_emp").sort(["qi", "size", "lab"], descending=[False, True, False])
            .group_by("qi", maintain_order=True).first().select("qi", pl.col("lab").alias("main_lab"),
                                                                  pl.col("size").alias("main_size")))
    c = c.join(main, on="qi", how="left").join(comps.select("qi", "lab", "ssim_max"), on=["qi", "lab"], how="left")
    out["main_size"] = c["main_size"].fill_null(0).to_numpy().astype(np.float32)
    out["is_main"] = (c["lab"] == c["main_lab"]).fill_null(False).to_numpy().astype(np.float32)
    out["comp_s_sim_max"] = c["ssim_max"].to_numpy().astype(np.float32)
    # share of c's other component members that share one of c's added words (-1: no added word or singleton component)
    same = lab[I] == lab[J]
    shared_in_comp = deg(same & share_extra)
    has_extra = ~empty_extra
    out["comp_extra_consistency"] = np.where(has_extra & (comp_size > 1), shared_in_comp / np.maximum(comp_size - 1, 1), -1
                                             ).astype(np.float32)
    stats = {"intra_pairs": int(len(I)), "edges_at_0.90": int(e.sum())}
    return d.with_columns([pl.Series(k, v) for k, v in out.items()]), stats


def label_train(d, gt):
    """MATCH = (s, c) in GT; DECOY = c belongs to no S1 in GT; OTHER = c is a match of another S1."""
    pos = gt.select("s1", "m").with_columns(pl.lit(True).alias("is_match"))
    matched = gt.select("m").unique().with_columns(pl.lit(True).alias("matched_any"))
    d = d.join(pos, on=["s1", "m"], how="left").join(matched, on="m", how="left")
    d = d.with_columns(pl.col("is_match").fill_null(False), pl.col("matched_any").fill_null(False))
    return d.with_columns(pl.when("is_match").then(pl.lit("MATCH")).when(~pl.col("matched_any")).then(pl.lit("DECOY"))
                          .otherwise(pl.lit("OTHER")).alias("label"))


def auc(y, x):
    """ROC AUC of score x for binary y (rank-based, ties averaged); nan if one class is missing."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(x)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def describe(d, feats, by):
    """Per-group summary (mean, quartiles, p90, share > 0) of each feature."""
    rows = []
    for f in feats:
        g = d.group_by(by).agg(pl.len().alias("n"), pl.col(f).mean().alias("mean"), pl.col(f).quantile(0.25).alias("p25"),
                               pl.col(f).median().alias("p50"), pl.col(f).quantile(0.75).alias("p75"),
                               pl.col(f).quantile(0.9).alias("p90"), (pl.col(f) > 0).mean().alias("share_gt0"))
        rows.append(g.with_columns(pl.lit(f).alias("feature")))
    return pl.concat(rows).select("feature", *by, "n", "mean", "p25", "p50", "p75", "p90", "share_gt0").sort("feature", *by)


def md_table(df, digits=3):
    """Render a polars frame as a markdown table."""
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def cv_xgb(h, base, extra, seed=0, rounds=400):
    """Grouped 5-fold (by S1) XGBoost on HARD pairs, label = MATCH. Returns OOF AUC / logloss for base and base+extra."""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold
    y = h["is_match"].to_numpy().astype(np.float32)
    grp = h["qi"].to_numpy()
    res = {}
    for name, cols in [("base", base), ("base+sib", base + extra)]:
        X = h.select(cols).to_numpy().astype(np.float32)
        oof = np.zeros(len(y), np.float64)
        for tr, va in GroupKFold(5).split(X, y, grp):
            m = xgb.XGBClassifier(n_estimators=rounds, learning_rate=0.08, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                                  min_child_weight=5, tree_method="hist", n_jobs=4, random_state=seed, eval_metric="logloss")
            m.fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        p = np.clip(oof, 1e-6, 1 - 1e-6)
        ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        res[name] = {"auc": auc(y, oof), "logloss": ll, "n": int(len(y)), "oof": oof}
        if name == "base+sib":
            imp = sorted(zip(cols, m.feature_importances_.tolist()), key=lambda x: -x[1])
            res[name]["importance"] = [(c, round(v, 4)) for c, v in imp]
        log("cv", name, "auc", round(res[name]["auc"], 5), "logloss", round(ll, 5))
    return res


def run(root, n_sample, report_path, out_dir, metrics):
    """Full EDA: train + test neighbourhoods, sibling features, gate statistics, report."""
    from ber.features import FR_EQUIV
    from ber.io import find_dataset_dir, read_ground_truth
    fr2en = {}
    for en, frs in FR_EQUIV.items():
        for fr in frs:
            fr2en.setdefault(fr, en)
    feats = SIB_FEATS + EXTRA_FEATS
    R = ["# sib-eda: sibling structure of decoys (STEP 1 gate)\n",
         f"Sample: {n_sample} S1 per split, country-stratified. N(s) = tok<={CAPS['tok']} ∪ dense<={CAPS['dense']} ∪ "
         f"rdense<={CAPS['rdense']}. Candidate-candidate sim = mean(token_set name_core, token_set addr_clean) "
         f"(name only if an address is empty). Siblings / components at sim >= {T_GRAPH}. HARD = name_core token_set_ratio "
         f"to s >= {HARD_MIN}. Extra words use FR->EN canonicalisation from his FR_EQUIV.\n"]

    # ---------------- train
    d = build_nodes(root, "train", n_sample, 0, fr2en)
    d, st = sibling_features(d)
    metrics["train_pairs_stats"] = st
    gt = read_ground_truth(find_dataset_dir(os.path.dirname(glob.glob(os.path.join(root, "**", "dataset", "train"), recursive=True)[0])))
    d = label_train(d, gt)
    h = d.filter("hard")
    lab_counts = h.group_by("label").len().sort("label")
    metrics["train_hard_label_counts"] = dict(lab_counts.iter_rows())
    R.append("## Train: HARD set composition\n")
    R.append(f"nodes {d.height}, HARD {h.height} ({h.height / d.height:.1%}); per S1: all {d.height / d['qi'].n_unique():.1f}, "
             f"HARD {h.height / d['qi'].n_unique():.2f}\n")
    R.append(md_table(h.group_by("country", "label").len().sort("country", "label")) + "\n")

    # univariate AUC (MATCH vs DECOY, and MATCH vs all non-match) + coverage
    md = h.filter(pl.col("label") != "OTHER")
    rows = []
    for f in feats + ["n_extra", "num_first_eq", "n_tset", "a_tset"]:
        a1 = auc(md["label"] == "MATCH", md[f].to_numpy())
        a2 = auc(h["is_match"].to_numpy(), h[f].to_numpy())
        rows.append({"feature": f, "auc_match_vs_decoy": a1, "strength": max(a1, 1 - a1),
                     "direction": "higher=match" if a1 >= 0.5 else "higher=decoy", "auc_match_vs_nonmatch": a2,
                     "sibling_feature": f in SIB_FEATS})
    au = pl.DataFrame(rows).sort("strength", descending=True)
    metrics["train_hard_auc"] = au.to_dicts()
    R.append("\n## Train HARD: univariate AUC (MATCH vs DECOY). strength = max(AUC, 1-AUC)\n")
    R.append("Rows with sibling_feature=false are reference pair features or the extra diagnostic, not gate candidates.\n")
    R.append(md_table(au) + "\n")
    cov = h.group_by("label").agg((pl.col("n_sib90") >= 1).mean().alias("cov_sib90"), (pl.col("n_sib85") >= 1).mean().alias("cov_sib85"),
                                  (pl.col("n_sib_extra") >= 1).mean().alias("cov_sib_extra"), pl.len().alias("n")).sort("label")
    cov_all = float((h["n_sib90"] >= 1).mean())
    metrics["train_hard_coverage_sib90"] = cov_all
    R.append(f"\n## Train HARD coverage (share with >=1 sibling at {T_GRAPH}): overall {cov_all:.3f}\n")
    R.append(md_table(cov) + "\n")
    R.append(md_table(h.group_by("country").agg((pl.col("n_sib90") >= 1).mean().alias("cov_sib90"), pl.len().alias("n"))
                      .sort("country")) + "\n")
    R.append("\n## Train HARD: distributions by label\n")
    R.append(md_table(describe(h, feats, ["label"])) + "\n")
    R.append("\n### By country (MATCH / DECOY only)\n")
    R.append(md_table(describe(md, ["n_sib90", "n_sib_extra", "sib_hn_agree", "is_main", "comp_extra_consistency"],
                               ["country", "label"])) + "\n")

    # incremental check
    base = ["n_ratio", "n_tset", "a_ratio", "a_tset", "num_first_eq", "n_extra", "n_missing"]
    base_plus = base + ["num_first_signed"]
    cv1 = cv_xgb(h, base, SIB_FEATS)
    cv2 = cv_xgb(h, base_plus, SIB_FEATS)
    gain1 = 1 - cv1["base+sib"]["logloss"] / cv1["base"]["logloss"]
    gain2 = 1 - cv2["base+sib"]["logloss"] / cv2["base"]["logloss"]
    R.append("\n## Incremental check: XGBoost on HARD pairs, grouped 5-fold by S1, label = MATCH\n")
    R.append("| baseline | AUC base | AUC +sib | logloss base | logloss +sib | rel. logloss gain |\n|---|---|---|---|---|---|")
    for nm, cv, g in [("basic sims (spec)", cv1, gain1), ("basic sims + signed house-number shift", cv2, gain2)]:
        R.append(f"| {nm} | {cv['base']['auc']:.4f} | {cv['base+sib']['auc']:.4f} | {cv['base']['logloss']:.4f} | "
                 f"{cv['base+sib']['logloss']:.4f} | {g:+.1%} |")
    # per-country logloss of the spec model pair
    y = h["is_match"].to_numpy().astype(np.float64)
    ctry = h["country"].to_numpy()
    R.append("\nPer country (spec baseline):\n\n| country | logloss base | logloss +sib | rel. gain |\n|---|---|---|---|")
    for k in np.unique(ctry):
        m = ctry == k

        def ll(p):
            """Log loss on the rows of this country."""
            p = np.clip(p[m], 1e-6, 1 - 1e-6)
            return float(-np.mean(y[m] * np.log(p) + (1 - y[m]) * np.log(1 - p)))
        l0, l1 = ll(cv1["base"]["oof"]), ll(cv1["base+sib"]["oof"])
        R.append(f"| {k} | {l0:.4f} | {l1:.4f} | {1 - l1 / l0:+.1%} |")
    R.append("\nFeature importance (gain share, base+sib, last fold, signed-shift baseline):\n")
    R.append(", ".join(f"{c} {v}" for c, v in cv2["base+sib"]["importance"]) + "\n")
    metrics["cv"] = {"spec": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in cv1.items()},
                     "plus_signed": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in cv2.items()},
                     "rel_gain_spec": gain1, "rel_gain_plus_signed": gain2}
    h.select("qi", "ci", "country", "label", *feats, "n_extra", "n_tset", "a_tset", "num_first_eq",
             "num_first_signed").write_parquet(f"{out_dir}/train_hard_nodes.parquet")
    train_desc = describe(h, feats, ["country"])
    del d, md

    # ---------------- test
    t = build_nodes(root, "test", n_sample, 1, fr2en)
    t, st = sibling_features(t)
    metrics["test_pairs_stats"] = st
    th = t.filter("hard")
    cov_te = float((th["n_sib90"] >= 1).mean())
    metrics["test_hard_coverage_sib90"] = cov_te
    R.append("\n## Test (unlabelled): is the structure there?\n")
    R.append(f"nodes {t.height}, HARD {th.height}; per S1: all {t.height / t['qi'].n_unique():.1f}, "
             f"HARD {th.height / t['qi'].n_unique():.2f} (train {h.height / h['qi'].n_unique():.2f} per S1 with >=1 HARD)\n")
    R.append(f"HARD coverage (>=1 sibling at {T_GRAPH}): test {cov_te:.3f} vs train {cov_all:.3f} "
             f"(ratio {cov_te / max(cov_all, 1e-9):.2f})\n")
    R.append(md_table(th.group_by("country").agg((pl.col("n_sib90") >= 1).mean().alias("cov_sib90"),
                                                  (pl.col("n_sib_extra") >= 1).mean().alias("cov_sib_extra"),
                                                  (pl.col("sib_hn_agree") >= 1).mean().alias("cov_hn_agree"),
                                                  pl.len().alias("n_hard")).sort("country")) + "\n")
    R.append("\n### Feature distributions on HARD: test by country vs train by country\n")
    both = pl.concat([train_desc.with_columns(pl.lit("train").alias("split")),
                      describe(th, feats, ["country"]).with_columns(pl.lit("test").alias("split"))])
    R.append(md_table(both.select("feature", "split", "country", "n", "mean", "p50", "p75", "p90", "share_gt0")
                      .sort("feature", "split", "country")) + "\n")
    th.select("qi", "ci", "country", *feats, "n_extra", "n_tset", "a_tset", "num_first_eq",
              "num_first_signed").write_parquet(f"{out_dir}/test_hard_nodes.parquet")

    # ---------------- gate
    best = au.filter("sibling_feature").row(0, named=True)
    ok_auc = best["strength"] >= 0.70
    ok_ll = gain1 >= 0.03
    ok_test = 0.5 <= cov_te / max(cov_all, 1e-9) <= 2.0
    gate = {"best_sib_feature": best["feature"], "best_sib_auc_strength": best["strength"], "auc_ok": ok_auc,
            "logloss_gain_spec": gain1, "logloss_gain_plus_signed": gain2, "logloss_ok": ok_ll,
            "test_coverage_ratio": cov_te / max(cov_all, 1e-9), "test_ok": ok_test,
            "PASS": bool(ok_auc and ok_ll and ok_test)}
    metrics["gate"] = gate
    R.insert(2, "## GATE\n\n" + "\n".join(f"- {k}: {v}" for k, v in gate.items()) + "\n")
    open(report_path, "w").write("\n".join(R))
    log("GATE", gate)
