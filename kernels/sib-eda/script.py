import subprocess as _s0
_s0.run("pip install -q -U polars rapidfuzz 2>&1 | tail -1", shell=True)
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
    num0 = pl.col("addr_nums").str.split(" ").list.first().fill_null("")
    a = s1.with_columns(num0.alias("num0"))[nb["qi"]]
    b = s23.with_columns(num0.alias("num0"))[nb["ci"]]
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
    d = d.with_columns((pl.col("n_tset") >= HARD_MIN).alias("hard"))
    log(split, "nodes", d.height, "S1", d["qi"].n_unique(), "per S1", round(d.height / max(d["qi"].n_unique(), 1), 1))
    return d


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


# ============================================================================ Kaggle wrapper
import base64 as _b64, io as _io, json as _json, subprocess as _sp, sys as _sys, tarfile as _tar, traceback as _tb

W = "/kaggle/working"


def main():
    """Install deps, unpack his src/ber, run the EDA; never fail the kernel (Kaggle drops outputs of failed runs)."""
    metrics = {"n_sample": N_SAMPLE}
    try:
        _tar.open(fileobj=_io.BytesIO(_b64.b64decode(BLOB)), mode="r:gz").extractall(W)
        _sys.path.insert(0, f"{W}/code/src")
        run("/kaggle/input", N_SAMPLE, f"{W}/sib_eda.md", W, metrics)
        metrics["status"] = "ok"
    except BaseException:
        metrics["status"] = "error"
        metrics["traceback"] = _tb.format_exc()
        print(metrics["traceback"], flush=True)
    finally:
        metrics["runtime_s"] = round(time.time() - T0)
        _sp.run(f"rm -rf {W}/code", shell=True)
        _json.dump(metrics, open(f"{W}/metrics.json", "w"), indent=1, default=str)
        print("SIB_EDA_DONE", metrics.get("status"), flush=True)


N_SAMPLE = 60000
BLOB = "H4sIAHzQtmoC/+1923bbSJJgP/MrMKiZKcAmKVKyfGEVq0e25WpP+daWPbW9shoFgiCJEghAAKiLbfWZ1z1n5wP2vfd9X/Z5f6XPfMnGJTORCYCSXBfv7BR5bJFIZEbeIiMjIiMj+lv9rX965Z//IfSnYf67X+Uz4M+678Fg5071G9OHg+3h9u+s8999hs+qKP0cqv/db/Ozfd9altEyHA/vPRjs3N29s7Pb37m3u70zuNv53ebzn/4TpNNw61euAxf1vd1d/r7L34Ntc80Pd7d3d3fv3Nu5twPrf3v33vB31u7nXP/H/umFHyzC8sxPopZ8kG02+883//0N/d/Q/zr9v39n99727ob+/1bof5EHv+Ye8On0f2fn7mBD/zf0f0P/Pzf9v3t3u39nsHPv7oN7G/r/W6L/kzD/tfaAT6H/93buwvq/AzvAhv5v6P+G/v+/4f/v7Wzf297Q/98a/fe8KIlKz+tnF7/0+r97585a+j8c3K3x/3e3YRuwBp9z/f9G6b9t2w9XRZSERWHtJ2VUXlivwyKNV2WUJlYWZWEMLy1nb+m/h4Tnz6xHCz+Ow2QeWtuD7btuHyBsKMVm/9/s//+J9v8H23fvbeS/39z+P4nT4DhK5p91/x/evXtnWN//dwbbm/3/M+3/j/xkGk39MrTmYRLmPu38jsQFt9/p7MPAWHm6gixZnk5XQVh0rVmaW+FpmF9YB0MrD4M0n3Yt38r95DicWmWa9b6z4qgorXRmHWxvHeyITIU1y9OlVS7CTuEvQytIV0kJUGJ/EsZ96zVWU1h+HlqrBFoSTr/CvKL6AiCExRZWwnmOw6y0fIAZ+uUKXkFrGUKnR59OmR5bljWyzqDqXgwNjq03T3pPHz+BipHvsbCzCTcE4EH2MCms25Y/nebIFHGC2wkWOcEJFn5u7fTmub9sAsKGVrCcCgrWXrhdK/BLwDGAepGl0IFk2rHEp4Q+FXFUygk49fPIT0rIuvBLa5KH/rF1tkjjsIewrCUD6iD3FS2zNC+tZLXMLnAskkwmZWns5wWmZbFMK4Iou+gXGbwI8U2RdWhCiuM49POkL0bSC8+hSQG2pV/Cb0sUfzOLprN/CYMyzaP3YS7KEjRvmpYeTHwi8xaZB+1crmJK7XQ603BmeUUG3XQKd0R9z0OoLbGKPie7MheUOPYmF55AD+fEw1Z0rROZAoMpkoIq6TQMvJmPjYOH466VeOUChm4K+BosVsnxeBtJjqgaxu411y7GaZbj3DknEeSG/4RsXcJoF7EYcfpYjjw0vCjzKCgJ2a3wZOXHEpeJJ8YaABOtsXV4RA+q5ZCUZH2/8PPcx46JZJdyBe25AjMXLr4AM0UJ5oKVcrIKNVAjhVcnEQM6W4S5lsMajwmAezg4UnkDI29wZd5oZoEU4ASRi68HVYUEKAVRIlmFKhHmBUBrs+O4+rv+DKb+kOfzMDqi7kXYtwAebluHJ803J9FRBeIRA+/TIoIsy3XAXBhQWHuhA72cxalf7my7/Tf9Mg2KXGtSlkdJ6cxsyyIyaH3A7l+OrA/Y5ZPIvbRguPMIsOCc0wJMCyQhBWw7TQN/wu+wYfS4AiS78NxLG4hnvCoW4zf5KqwqxXYW2E7oxDx0Bl1L1CZw1zXHuFhNoNcn0WExQnpFWY6MHH9sjkrLQAKc9mGpDwp+ngNIc1U7f+xaj7q4NrxkDCsO11sBdGo6HvQHQ20FjrW1WAB1qPVeQn+O9aZprV7Atuf9JHnfgmut+Iaf6QzAZXH/sV/6T3BlOx/sk8geYY8Pn/fz9OxI6zZMOHS6a9kBZgkiyBGkcUuORuW1j01kA2A87wMu+C0je2n2DYhE38+yMJk60xm/gu4maYlvqr4KQml0qABKtPTHol/w6im2UXZCe5ZtgqQn3ApIRMLGaW8pn2iXHDcYVNiuHGiEq1Pq6ax/FpULIA7xapkUDuWMHVGF20eojg17VJT4MaD6NCwC6BuwEjzj/RSYBgdbDFgXR37hcENcRfonEe6uhQNgK0q9J3ZSfin3aaiWtiJveBeqsre93R3bHcEKgu0X9voEtkz4EyL/QiWsqABkWS5hU5M0uhpX7AbW2QfCLrYj24JWIhfTD0/92KkIRNwP43AZApVwYfHZng1/9cR+sYhmpdMbuqL8NMcVsorjwhEpP6ZRQhWIfkMDYQcNCsACWCHRFLYe2oN52NRAvKF+QMYV1lTQQka+QzAjxCeNTC7k8cM9TsC8xIu5FYfDCJ0BQbIcrT7FuojZQGYF2DsYvAwoOIPjIYU5OPOzpZ9P4rCwXTWwwBNA82D7kxiCZTzGkiOJ5thPXNR2YFeoTiXlmjBK+3GJiLI2EzbaC4CRSWQ2qIN6VYNu3YaGKUwzynVxImnyg2Xm2S7PbL0HhCR5mMV+gM2KcSYBA2XXqsVSAE4EpaMWlAcFHWoDzHIIP3zA3zEhmlgOU2j7Ifw9AlLoIaoorogmF8jusVMAaS22d+pMztI/96YzJL27Enue+HEh0ecEpkOhGYKwT2yRT3AfRgaEDxNj5ID9G/LE/nIy9Ud1btDxYc1fwI8xc3ldpLWoQPRzr5wRYgFBQHo4rughtDpKsNVD1X7+MshOkyEE4MNDWzzqgwX7JQ3OmpfQA3PYzNEFRr99dLUxdLDmChmOXG2m5DA61IIrMt1wJG2UOLyzCUxDgtjqEXswdqB1O27bAF+3QSGJXzcF2zoKbX/uCRDyJwyY4qS0qUC8H+8M8BfM0Xi4i7+OwwtKq9iMO12eyGLs2FDC7l6xZSOqG0sGwEHl2fjuYNClt801BOTtLQqmKBFwRVbvm7ro8DW9+cYTIoR8xI2ua/X7fdfCPdSi/YCo8jIqCpBeJe0UAhRq5kxaqggn9Y24RWpDRd5Q4sByffyj87Q6vWwjJPjYRkyqQZIkRQ2M2z6yQBcT5rck34Gt5cGwK8aDEun3pdvGe6PozmL/B2r8YW941F+E0XxRXkJ3opy45Q9aZ62eVY76g9ll0cJj46AB4rQOWsvgmHQAH3WMbeki5Gh2ERONLmIrAMt+7tQBCL118IjKhcwDPAwQl3lFIyoLlG4dYXj3S44wLlvkHQmUkBURuTOEwqnD0VHVX5Efv5gbyrpWmowPkTlkJvaoay3Ss7E9g4UCSUHqx8hOanUK6oQwJP/IeiYcE+alUOQBfM1gAnmf1/nK/fMsToEHkcopGJrUksovHKBihIoonemEhc8aI8VDucw/iScCLdkmx97ZvmcFGTbfTpNjPwfeae7nyGecLSJgTIvSv/gkjnXiF8AzmbwFNJs3BnxAudGVG62UAhR7EU3PbRJ0BG1eQx7VqNXZYQGmFJwSMkZqWNfk9SU3BiMJLccOyLZTc/TWWAi5H/K0UDXVWitxSeHqEaLKBKE514DzdXDwoHXXlGQqLtI2mHqZVvH0QoahkVSdxHa5BvT1bdLy6vIHCVyHMEhd6BowDLMoLqEi2QYq1Y8KD4RDkiVgPf6jVXuNMwAI4CHbALKG9Y2FMojQEJmsjklEaB9FQo9IP76v0ZPdsHenIii7A6lMGw4GnqlOAyzuIVHB1TxiLOaFBSspzGB1wS72g6zjB8L6oqRVhspNQGsp18CGGkKDk+CCYOM8RaxflUopWBdfI+3IvhKUqoAOyzVLumEixlNrckHlitVyCU/AZamFdDwE9DHIBY5GC7OP2GAZ2GDIC8YjQ95uQMYxvgnoSs755FphfgzR/bAYKhyUyOfSdDeTAdvmgBUZcHhaKpOSagHCIy7BxNZ1BY5W4zEM4PG2DuywjvdH66BOZ7ahGuE9ATpFu0LVqOsXMAyItaWGDeCiFJ7Ooc7AL4hePpFaLkUUIdN6RhFKINYukDlPk9KPjapuqaWiZEexWCrqAA816lBb3NgAxGj5zAUaEyUGsUvDBX+p4bCsaTZwZdOSco51daEgMZDIQ4qbIu2zjZlpDEBbK2sqHoMaYg/k+m6BdjVFrHWHcQkQTPZp6HbVbyGcGBr2pgYVFgCzM00dKspxx0PZP9VB7sU3Y6swaKvonKVUrTo/hWvghIf2eLtCaywzIjbm0l0z4Ci/zWbR+dj2Ars2XvoSkuMV4erx53OtXTghQNscfR8SfKhQZdBi014mJiK2zLIG4qb6PDX7+shoqs1M7nZFQ7vYGLETHLF2LSOpDeUifip0tmrJNF8aeyyeD7ZC/Qn9xYZcKWmvJTVYGWs8q5aLaWmUcX9tI4z/GPY/O037n+HG/uez2P/ca7P/2b13f3P9+7dn/zMF6Tb8hY1/rrf/vXd3WLf/3b073Nj/fC77n8c467hF5hEeclXKD9YMOd++ektGQAniSmGRgGJ9lMoOmzWZvrVcxWUUQzk0hChAhAPhLbRCKpVbTpSUpGze0vP1wt1esfTjuNt5/vSNFUcBFnLprClfJYUVnuNhU5QkYd5j06NSmGEUoZ+DdJkBbCkRUkPKFJPTxIJm9zvP9UaJthTWAuDHofUUdvUApMQ8yvAwRtnkoDlLgAOgbHASv4xOw/ii/yn2Np3nLx/vPwNux76677aUyVlaRL0LHgQb5jHAb6zC/GJE4uB0dmhPhNG2h7NhH5Go+LH5Vk6ScfjQ6XjUtAPmnIXWbAljg4eTSph/mYTWLBvetegNjDL0Fof7NCqiCQwfDLDlQLemIFUDM4eWMuGqgAc/yNOiAJkojgu3odLG+WFunSyHBKJ4ykgBJ0jkPRAv31Tv9ONx0YuRYUERVfw/yCEOVdcPVlO/Pw1PAb/4+ALVY0O3ZlGxhPFoqdKhapARxPLjmY3QRh+iyxoDuCQRsQhPPDSPB1QcW3fv1HIs/HhWM20QvZB88tI8dOGXYo4YgR3EEMDXCRoijXeH28q26e62N7xzp5pBNBTo4QljHIcC/RGtaZ2kMLuszKZJpclUmn8cXVhuQYiHEiN4hPb0eFKAFCB0SQ3QrAYrFwunRPM8xpoI1S2RX8KyQQMp1P9Yi7Qordd7z604PbOcvwz6963vHoKkzqhf4QqhBkoIqxxkg7I/W5Fxn7JBo3a+StN4/zwMVlAplWIMRsWLxGXWiuApG8hAnKiLjUnWD5dZeeE4+J6GFfCC8x0OjvrzsPQUgobLSTjF8fOmwC8lRZSCWOXWjzOHd3VZfJU4kYZkiGACelSZ6sRp11qgIjOybllVQ6ytLSvpAuGENT10m6/W2Q0xuHabIVQbL0FKVVIsZm1YoxwWo/AIc/Z1hKNUgXVeEb0Px/QTkSUHMgYJ1RAVNzyJhCkGYQqNBj2ipuKEuFikZx7g3xxplzfxc3EAV7elUYNNGN3ECidxkRaH59UoEAkMz2GpZg5MT1cMWuKakiKMgrLKwFNP3BLDqbB1OiYrRGFOeOc+GSDS025dH7pP2xdvWLSJWXITo8PDMzpL+KPlz/0ogZUhU6AOUSNuZJMUOod2EoVVpGQ3S+Zf0TKCzQYv7MCWEtIpAmTADcVyRPOsc9k0t29h20diewSMLlKgs8JklexwmbytJ9fHAneg94/6xcLPQlgiajV5QDXwK6I9patrZE5MlcwfVWE1jDWtzB8PT4rRCeKoeF+tlUlYQFV4hIA/sLIXQMiMpRCY1T3Sqgu8VkO6CNflifVP1qPDoBgFtDhExf03ZtauFZGFBG4qiBkOFO7KYYHforLhERKGaDke1szYaJUD+KJu3SY6FhXUoaaFG7/vVv3GpphrG1ZIs1yhmkvqWQmmOML9r5E7askNpCRqzy2B/VgbElohLb1XZapq5j7gX+5AHUOAYyiOPHXiyfXwkkcVbrZyTB2TFxlZIz2LWNBVrwi02yd6g2yA+SZSb4z1r9shA5WrmSFTimaFfKyYBeIVbIFwjSXVbh7cXWcDXJn3dv8TmQaTUTvq+PnHiditRWn6iQPsKnNYmUwzYdoA81wi98D7CRfFBolaaJXwjB2SOXCZOjxVLoD4wvJP0wjN3IhRIY6XjmNBMCCet6Ob1jYqOzErO+HKKPXwxKxMHytOYiO4bGWbwwVbAdb1SGI/0k/xU+UrYPCic2pRc6+qsh0jBS8CRaJatbSGuazRErYxBRTIwyyE+tHU5fjYvcZAVpnTRuf93AcZynGvs6m1SQ3hSbsKaLEo2GJK21pS2F5ANtwZMbvP2wGeJxwTO6WQ6Wqgul0KykA4Gy1T93etU6eJHsRlegHqF5w1p75kZru5/7m5//kf4f7nvft3Nv4ffnv6X3WJ7nPe/9zZ3dneadz/3N74f/hc+t9XfpSr+5PMPqoboc4B7JnixgBZ2XQtNMW7wHtFaKlchNN+p7MHMqcCgJY32QrNb6SEivektkDIzcOQTXtif16AJFCehSELoOVZKg3wumRK15FK6B7yi3j9UMF3xOXPBC9B5nMQnEG4fZFaintmszlUBU6NVnVQOdkVMrRUavoJ37ycgWxeSiDY4BVwEmh9R++jBPVmDrBFqJ6GHh+UZGpkdHGFWnQ/i6az1fv3faE+A1FkipdgHXEzpHcGY9ZlZTmr20DIf3T7tvtV5+njJ70zMlZAuf80zGM/E1DTMyontQekJBA3OLm3Sx/vIuL111/uQqjqixRc8HftVR87h4Mi8/yzn6ffR8lxHOZd6xkaNBbQnyiplxPDI4vxKH3SRdRHOFXaRdSb3i4NYh/qpVs0B5kfhEpZ8zBK/PyiNqB8ZWZI6GbeYsYZAkkBrc5gvqoLfsBfShszpQiUjnWcIoxnXcv3pAqXf2gyWXCK3L7Zteatigk1dc19ClcDRhcrSecl6kSjMnqWVWtiBLStv4f2uKfalUFZrnEdkLI/rGefrMtOlmKa1Mq1keXKwHUliw+tq+d5WM+jQKJiV4IROh4oLwuJFLO9kWwGWoMlQJXg59I/j5ZQBVpFDVsFgmoikQZ6gPFlIaaSDf61CawuFTtQWbWgf/SDwMcr8lAdIggtYcYdNisGmV4kuKSRx6qUNg4/eyeqvyhOqvSHgUx/iDKtSv+e7mrCCgVq68jea5In0NUcsuyd9IkaZfGF8zBw12hqvxA4Z7bZBOadoXqLwP6T9X0l4EfmzIu8NK3Dlmk98838zh7q5r531xeY1ArAiFxZgBwLQBmo6TaW7kEb1csf6VqOUnVw3m+sQRc7YiAMvQKcCXsPQKDsDfuDqorluRwL6CkeRA1xSXD7WjC5aBmitc0XRA0a2ia8QtWtyUnRitlMNYPM8YGsiDvvQLp/TCc1Gsok2sg2lrnP0vw4zIsxlmojSMAieI9e8oGjMH4ls9WupZnCyoc4nJPhlW7fKp9gSyvUAzlVsI86D28OG+1qG/XQU1R4Z+HkU6oVQwdic3QaTtWtzUr7/yrMe8L6WWSyCuIb0BtBusxWpTg5RS5jL4dd3lqGyxQWmZOk1quLcoG3jCY/wkagnaMmysbXNCTml3hnBlApqBni00s/yLko6rQczMoXUclAEE0e8dK3+YpuvZr3WhEuHtSjcl3dbuW7rLbrWu8MHUg/Rf0u8i6OvFT57nwwsI2rn77NmjJ8NayZxddvG4uetV28VJa2fEUVzeugx+oKQpDbV1/eNqysacbbbwLPgA3GkZhFccxW+FrlUG5QXWWm7ULyoJWpPfLXvMTwtpqwpffE6VGXzA/CYowHARUyYZmRuGZGx10nEbDCgDJ4hX/IJhOBlrS9A2wx70TAxPBClOwwg+GD3GK4BXmtJESiTub1NNCEkrSutnh5fSVxlxh81tuHfHZMHVD4WRYeEEX469P+g11BZtypOK767Un9bmD90mT17pqb9zXw2iJuwm9/KRAPOSC1qCsDeh4Ml++TUMaHRsbKpv6hyjkROU8iRFRx04luN1G18qCB9etGliC3+b4aX1ejG1JyZnitBCYQsUmDQBFLPhWP2KcrQN7AR0IzBUokbbJr1wnXeZ7AJrV4n2Ceh5xPYA7DAUVX9KTdK8Ucdo857tbEwXQtYlhaeA1sO6NYwdejagSyo2llZ9Yzor1B7VhPEZDD4Kh285aIIbTiQzCCwtgo4HtI8MWKrtxFbrY5kGk7UyEEgDTh6LI6xKyqnnxC1foG9ks0AznhD9ojVO6R8yEbD/+JJTCWImz8tWeS5KiIYBhMYGURlp8Gi7hKD4p5V0EF6e8ngYVyV8DFNREBQ/BJkEWhK8D+eHZjiJrs3FdGFVOvOulvrYCwYM1YM4nTapIJNx5thr4GLa4G3wp04ReIw3hjYi6LIU4f0SGK7dbpomoIZKo6qbhzAa575fgS/Cv7jNx7veO8cJpdlyuKK9CerlkNEmALnl0N8nocA97G8wkgELNDYnWOkLOa69D0oW2TBBoQJwLiRIfo/1SIZ3hTBbskH/BOuUpgqZIqRP6hr8nZQsI2oeEFR+7x3Jz1+vXHtfiEebiH88knQ4hhy4gneu0sTBx1K2giRa+VkrzwhAc29ukke/IJw8gA0FcAcGIMRYCBpYMryMFW0dMnQJ1I4ccYDZnWvMfSMiB0wKmwRWOvRGtapwF2vWSJsiRtfcB4i8WmLyVYmviCVn77El7PF2JBudra1pKCjRvKmq3CPTK5itlhsjQoEPUc6YeiQXr3aUGbCXhaT2vYmAOft+wWEremAiGFVhWohCvoXL3Kak369TXp19akf9WaTGh2CR3nsoHEj8j5tz5qqGG8WbtCV8uWweCKmqPBIKvBkM83HQusjeQ6uTpba6TOMRslySs/XbPY1lRVbS1X9Y9r4N1M/GzsNFUFX1iLdFWEPcg6QSVimAMXPCGXkiy5TaN5VFrhFG9iO/cGu9ZpYd0b7LhfwZvZLERzW0uaj4Pkxol4lACCDlp0X7T3JQ5P1/dEqo5aOyNUSdpZgTpUuIkrmzWfNRqpKDHnI/E9ScWpOUT8xYGDk9t/dt5Nb7v1e3l3QWhn34/SLrUFhZOJZ+ko8stBNsbdnxQ4RbWxh44WiZ840D1cetXzxHN5SlgFPszIOmZSYE6rh41212FrjJcgGzVpsywg1QazfSdtmAD99JmmT68+0jesttlZOgHUeAuNnBBgfi+cgMJEvju4bV81TZy/2lt/Djy/xvcYeoybMT5+jfH5CSAmdKvEo32J4NCva3iMc7qoApxGQqV9xf7WhaDGBno9DxzNrDcvv/NePn58gAa0eHmhaUQ7668yPNJ2SA9SKeXmdalhXm8RLI0urwzDFowV4azRWOu5TjOmOx7pGv7TFjU5cUTHXesU+aFZPyrDJczC5To/IVSX1DSKY/KqX6SOxi6g6rQwldLiPBM2h1511K8O2tGvMzruoNJCHyhO3bG/GWmvAWk1nTS6ianpk4ipqxpQTQbnRfd7xvzIu9gBuhhSv+noRL9yLRWtM/tDcOlBa7yTulq3KvwprijX3NbmehBQs6IbNDlobXLws5sc3KzJRkVHHXP4lWuA60cBxVdAlOYQWFYNSnADKEHTSaKh46cmImKrVc1m/oLB+WDTNmoLbbhD7J1AdtS6SvGo9f0l6qLpzgCvmxo1YH1Bl9xbehNt7av1cxDNE1aip5XDOqldBXligjYiQMpt8hi9CNF4QPJT7ohTSD9L1yj3sHe+hc6jo1kkrreRg2/HfgSsWM4nVI/Ts6SE//h7H88GMzS9KWxW+yNM4voswfVF6AwnmpXs/MYXt0KKMsxY5/89VsCu1IknBE6gl06n0Hzah5AlTNKkxw/+Mk3mFnoY7CltMjW+cC0y1OBbKr61CONpDy/O0LECHhHREEjrGRgHpwhDaxbhfR/kyLFK4DuFpQ3JL4LoDKrTLmEOzhMjnM40/foK02Rh55s0OD5S27NXVJxeeyIfJnVHE53GcZC9zqtV6esuHCbr803koRa2fNruggIz8fkSCiqSFw9CrkaCCs+vOMRSoPy1oCYVqGUkW8XXED7YgMNe4snFNT3E2o60I8KrhRyjWQJWtRQB2jL6BGiXaiM5jvCwDDqGG4rjiMUPc0hjYTlqvdPSt/VLnXOUSKeV0xnyIBdX3sDogY4uJaU5xNqO8PxjVnppMoYcXStHEw58sglvbeGTji50rXfaYpODY81Vi3QwgreFqllIdBySWQx/LsXS1vnU+adj/6Xo5ZwdKUWyB9hLrC3NaXSMOzWHM5rDDzgglzCRCbOMh9jiI+3sc3BTRVMDJnRSwoQufjJMxGsURSYkuPieRGVdZimAWAsVRlM4QgB8kwae6Buzc7J1qyEhUbq7tjnGxcEvrD8AYe6d5VFZAmnbT+aA9wv0E/oEV+ICwwVEp36sHDjTZqB2AUELhb0h6szxCq6ipBQpo/gKakEhvtqDiCiTwaCoRQEEurpCUl5Y9reIn3Se9Ap56iDKWDlA2wyGx0iBecWzfkCMzpPX3v4f3z79FyQPvAGiZ3c8BQaMO5QPWDQzgcESUm8xZ8trvyjSAO8HMyx+DPFdR1AQagw1BTNMjcYhBFpq9G7OncLEQOyamEy/qa8itcoCK1fLIetMYCUs6AX8mlLmAmaUk4oVp4SAAZQQFtyOs1AkpCuZRIDCPGmBJVMZHNeLIGW6DlWmVYAXoR/L9vjQDe5QDIgRcIfw58lKpPt0gwaywuqvRvYU74Nf0Av6yZmBKEKjeTL4t61SadooF3J5BTRXNAsGbwlDSZ1bLZdRKapbLlFzJ+oLUuiemBLYG8tUcDVBWkaiMAick5SnhGqm6Y3TiSjFP0U7kzkwU2EuUQu+wyTCaAyqwlmaTgVWxXhXW2t/nl4ImPSLQZJOTCSzpkuOICANeozgN+E8DUJxqAqZglDrYVKs4hJ9RfAswHMYxTwJ/E42V3+VULtkxeKBK8YFk8ia8SFM/CjXlkeosYE0ZYjI4hkBkAmZUYGRwrUs/cSfh2qJzQHLeKC4jig5hRRyMy8g4DN6KuY0AhFOUS9I78Vv0QOY06UfMJ6Jh4hfFcEiTbkIsM1xqFUI4MtVGYrq+InKAC0G1iEKuCXiSSF6VAp8hj2Ek5LwTCy+1Wnor+gAHH/GWnVzoK9TQUDgl2gcEihMg/2IuzjJyYpJpOZhLoZ45i+jmOuln6Jm2NxWBRmRi16IR1WtDK9YiMXCT4xvYbBIUuydKK0lCFRFWBMuQWRRS6iwowhzvJkmauAHhdASFQVC0yyiQA/bC08jejiEjZPH3T/m2Yj9gFdQdCqIJ/yCdUf9uhTilD+dejPafDxti3PKSn76Foq37YJ0D52Yf5abolxtmywP0UVM1O34MZrNX0jho9JCHCcgIpEtbOkAG8DMmm7gw5IJ2s8BnpbO+yhrzde1ILVo2B8JI7opMvGHzixHkfIwTI5Yb4Mi5oz9JctdU2pwKAZBwvoQyjvLScODuWf4gL2CBGr/ke7hBCpreHEs13iNLbt1tpA7BjN1jpbRWPE5VgNAj7SQIPB2WHt7eVPFu4o/IqvCWCLl7H5rxJFL9DEqriMrThrdgoxt4tZUIAxTQmzI5BfCFS2iLPushaciWo7vD6RRXYVuzxBJGIOUlEu3DIiJipFrMiVb9iXrVPEteoBOureFb8aywgrz2IWAOOaot1cccLQfRennFGul2zWiKzwg9bm41B0FH1BcIvRLoLf0WvHzP56U+5PF2Vdd6wUbXzsgdWLsARKn0CODcAYKAkPjre5ZW9wPcF6x65Uty3lBv3QXlh9+EQm1NCXUi1YJ1XTOSUnrfEDjS2FJs1YwJQC6YHpRlziztGjzHXq939CEXaeq5VnPbnrrrZyuUoVqsHVoSrGq5RG+fOEdztd6daOQpuuN0AOyiOGUKExEyVXUy9Vt7gvWDeBpeM2nqIxeQUwqLrdrTH130czXdBTzAsnNlhl0sE54ENX2nj3TbucJWgVE2M9cutmm3vXQupotS9NlFgIfRVEdQSg7s4Drw6CN6AftFJ1ARdLPGpKV38Mg4624SajZqONVJ471KKGl1d2UBM/+0E1vzay3aczLGyhk92X2mmlE3ThXs57t1k1ka1a03Z9qOct9KKBRhdd0XvNZzGITdWSEJ2LJULpFOYlcnStJtuWLwHxxIyuHCdor+TqIyhb2VNqirat6MrlhfRXMwpOdUqoXZzJp2gPx4bF/ut5wQqw0SGdeB0ShErIVrLzR06BSd3NtfeP/d+P/4ef5/717//7uZh395vw/ROkv7/z3ev+/u9t37tX9/w63hxv/D5/J/8OzlFRC8rw6WKBOGBge683Bv4AsHofsbAEPM0S2YjUhkQY4Snrf15wOpEW7M9yDR3/Yf75H54xhAgzkhRdNDYWB6dG2eqNx702/tjoAGVtBpV0qfUIy9TAWK8uPuZOnadmIAY19h5d06/6Co26jSQx6ZuSjly0+bA+LEmQUdiFcWN+BIBWHVoJ6UQyWrjyYCjcaZNqM9XVhZPoZMFd8FMdJtmhV66FuW/6iXE1DDPUUFukqZ220gqGZKgMHLItHBXbZAMZCiU29st32e1OBDE4OmfBECeb5RVo+gTGe7ud5mjszW55JbUFvY3TyDO/g7wds66XS5qCyzuPWOtgEfeD9KfmhvSXev+iXxSmhVN/64yoldIvQBrXwJ3GI1x+jMJ4WIMBcyLmxTiCfFjhPBq+lWoPilKo0Am2+w3MNKkV2bnTNsis0WR5KOjm62hwzvq5RhAmB3lsBlqGhPPv34guSwnLzJiFzG+hcu1R6o+uq5rqpQTAngXQ22kLAq6aQ1FgKUnxlzSbloThwX9J0f9n9EhfBl5dfYR46nfStH2AP+UEZi22jlc1OtRpQI2RgYEsjxG1UDPeiYYxZCkQP+wNlvxQZhogyUlAvtj+x9LYo3ZgeHKjtroigfL/SKOSBqmvnE+vauaqunSvrkl5MZHAqEdwJGljsHBlTjEoeIHZlvioX+iA3plgomKYWl+hRCSucztHDDla0rGyLUOxDso/S98HQiqbVcpuXteW2fpYFuZE/jKby0DSWaTv6X792P9gCOby2reYnmxrbbKU7raBqG5CIXMUjiBdhypqiqaVN1VwPb2DW01K7oYvtasrQptZLRcBb2o24csurosotbaVRNLCReipwD3mDEFpEGoJC0twhtrEr/UYZURe/xwJE+/FSL14iJ8SSsQTwgNXvIQ4Bhkr0E/1H/GMV/g8E+QeJrwopYUumKJTwUjPHwTE21J7Ya3EcsQSExN3ES3PYwYSlJQ4t+zWoRhY7oRtN1Wx8W/GOx8EM+s6AoTVaHNEhhj5qAhCxo1reGFY8nbV6Vl3RaW4ObuU8O83CRMybfYYRn4Wz+LENe1zvvk2OtGeaq/0+zTlwAY12vSs/QF2X7xLbvOuFBtO4jaC70Qgdo6C7a8etm2lLuB/8S4A0YTgbQW2j/9nofz6b/uf+9p37mzX3m9P/LDEGUPCL64Cu0f9s393dret/7t3b3eh/PpP+5znG67GeDPq7fAwYk89IYOuI+xLRcyutkJPRDSJ0dpXM47BMyVlQEK+m0hanVf9DfOISq/Jmg10ny9EXJzH/Fac4CUt/DO2AXxc190eYf4uyi2sdlZiSzgSvJ+AYXpKERApypXMbmBw2frN+mFz8gG48Ebj0kbQM/cR64mEb+MCToX2FuhTMj5qIeXSKdj4g4KfApeJAEH9pTUD+OZ6mZ0lftpfNCbYpUgUAvEVfHRktFHujDv2B8UPDgIobbRcRh4q791QkWQoYTwLUTwdWSmAYxiFjxrQU4UoltOvDsCPH/eNV3DY22rQySDLdysMrG+/LazQg1Q0shl4XYQzQxstaTWWmm67wvBsW8zQOusm8bqu+zuZFv0lCHtcqwwYM7oyhEQxBC8eDU4UbNsOhIINQNjEqL2cdGFkrp2vO0LoNaIj27EbRLWvtK0yENLOxPSPPp97WvV3rZA2aBk/OyMw2jW1soBl8i2RmH/VxqTq1CyeQwasoEuZtGKeoUb8aipAz14L4pgbhUlrsTS5Ghr2IPeH7sdNqXUwuzFWBwXtFO5S5jbiQMbmox679NTiyjf//jf//lvPfO8ONAPDb4/+V07FfVgS4mv/f3h7ebfj/3x1s/P9/Lv7/EZ+b9vx5kuINC4vcAAhcKOi+COnv5EGTuGeGpwPi3Ar9znf2yT5Q+Ludh2VhFWgyCNy2BIVu0mVEVfLC75cWMs1FCezzsvLVj+aH5GQsDztU15aqx8Iiyk9NjFfCyBk+7KmYAdlz+Bp1OpU/OoqweBbmgY+O9/0Ar3z1ZnkIDy8fve7NonOURH7EcHklxiXIw2WKrnodcraFPV8W1nGYlW5HmTKy6xhVwzJKVoVVRqU8K6eiPSwqr/Lx6TIeEgcYSpYcRQiA6A6PDTXV5Qfr8cM9C7ijLd92KatMxwJd5DVAgsDIlMCeSl4PpI5O5XgMhQO8URFS0UZ7Znj2Yjlhf9637DgO6ArfKYxoObXdTmWCuXbwlKkqSVn7L7aevLb8CchBp5FwNhSeZ3inZtpRHk8s0SjhTEj4EJddkwAdvsq+BfxQWoob7SAbvnr6AtL+69NXonncDwEwTXoSqGFCW+jhEACbxC8QjZDu4fFUh2MORBgKmGPQxqibZqyXARIglYIEX5G3rzKpMG9ahhCvhPZ6PRFsmAMQ4+l27+d/Ot7TF4+fPvIePnv56Dvygk1sozM4HzxAb8L4fe9Jt+pF//H+v+y92Pt27/VTtE7H9/dFvidGvof7L77de/ZUsMiYcU8A3DMBfvv29fO33/1BgtsT4Pae1HL9897rvTc6vIcC3kMT3svXT/+0J4A9FMAemsDe7D1/+kyD9EhAemRCerP/7O23bwWoRwLUIxPUd3svXuw93tOAPRbAHpvAnu892/sT/H8OWY/ksL/ep3PgPhIsjDaW24d/++u/9v72v//P0W3n96PDd8W//+t///d//bej21W6e0tZR3gM20tnTiBNI1I8Lc+nmKBsSWRUV3aWZ0y5YfURp9bXUBr/LKJWw44i0MUKzRWGB8gNe9/70CMMd5aV9uWNjst8bLdKcOFyCG3aMMoUVixaZDyDBZFYDqtf8tUU73Utznx0mhPiUtGuzVCQWRKOpBxNt7O0QSlUkFHYokb6ZXJSfWjNwriT6Fuvmq+newdvxKnseQAE3NqnL2hC41KVbdnaqR4acmQeU7uCIrP1iQoKY/Evah0aEVGFnQRVS1Gy4M3pS/9Ly5+VFCQEL32mCWx8QNTjaAktnvo2XgeXT7Z+qAjYVKwmgEnO778eH06C6Wy++PE4XibZSV6Up2fnF++PXP8dOau3KeyqISnaFAYcQd2mfnU6jC3w/w1dXKEuSNcddDVq6WfsnEOOKDCA7ldoiROzChBP8Znu4c05VKLlaDov8PD7l68fN1bBuxXSnx58wTJ6t9oeDAL6Oz26rbC/FexU4F3V6j7uRXL0tWTp0UmCQ2+wjLu12AWTFIRttWD7HDveKZR5jDnhsjCip7ZVVD55HfvFk+8ew9AX5sDbwrxKc4Akb/LpcGCQJnST3wmoBbw1IDNSlBcxeWKarcjkCTWr5CZfcBH2bhis+Eb740FJd/bjBLd1vuDsWrWdAWB6z/deMUr3l/5xSBPsfLAHeNiMrjZtOnam+9g7+IuA38FfdIVplw6l8dc9/EV3wu/jL8K+f1L5/p7zXQJOADI8fbH3rI4Qf343ve0U5cdk+jGffiwXH8P8Y/gxXML/PHT/nnDCe7a/99h78fZ5o7Dzbvphu3vpOod+7/3Rhx34iUW8g6cvvn22771++6Je5N0EyS/mttwPw+4l/Xw3qSgvcH5eGuR81VBdUYX5Kslmbo7xgtCOCR/9OFv4/Cj71yc9kSrXuKGJNwJVf1TmmqNze3dwhtcQi/iC6cHuwKoSnHm8gvWn+/ZxZSOXjWolJR26vPDhr0wSPioSWGaoqEXlZ6B1UqFrKfNRf7Wcsv/1nIjdIjPGjyDml2v5unoU7/lFc7Q4elCMK1kirBm6Vy0RRSQw3BaZYEoXGxiFHKg8XXCPLVxl7s14q86bp2+e7R+QjnGZk7Y7J3RnZ+pTSioWeUTf4msBDDD9WNJ6WG6JEn36Au6TQQBrSnx1ns4MWya7iLgmi8stKdsS74/jd9++7Dzb/5ZWkPC6Aaw5Q4pOYZho2ZdT+hLbR1dx8XE/7tMPkDTEV5oDQ+qLbPgkv1PmXW3lxUB5jE8u+CeTmIzh01cmhAUpNPBfX7SJvufLyYI80dONx8kp3b0/lbUUfk7UpvAL8UWX88OVSA54jAlSwX0ogjTjb/4KYwEDHQrIJs8TfOA6Um5WmYN0Ty1JqO//SBVRCk4J+hihvyv+zZ3lrvAgcxIPr4233GlevCcvXz9nlPmEifnk+TCi6Nan5qo5ufkIN+oRAy5nEMdRdvrR3ouXL7jTorcjhZiytyPVf6ObI9V7vZcj2fmW3nI/KQc0oLP3+PFrb+/hw9dqSXyhvAM4bw9AMERGVLgHs3OqMU99agn5ZrFRx8AzD7/MBP+UugJfyYpjPJyaz5P4lCBO0lUcnvoAXrqoIUhT9IjAWzENgJ8wUpbc/hU7UsliGi+MWoOPizPq3iKaAydJM5odcxKI+8eUJBZlRJXAV8BIWeYECY0oaTrZlQ1+5QJ2cUIdPFn5zCosqSXk4gEfZ/Q4Iwcvwu0NJrDvGywu7ND4icaGXN6QZdhIuLshDxuqmHyfnKkkziW9USiQMmdxppIkPD+jhvmo7yCXJDRZXHQV8eqaUd9ncZrmEvgkns5pdlaR8kaUpNQO2jHpmYYIb/ozVmfE/WRZWgi4yZxz+HPOsiSQGF9SVpMRSChB7UJVDs19xO56aSJo2Es/Xh3Tox8bz+iaBBPw258zEnA7aX+X9ZRn1Dj09lcsIlrepfhZSw5KsUJgXiW6fCFca4iFQOtAIHEdhWnkmmnw0Ej0ueXsKwgX95IaA19+UbU857kChoPHNFhQ8xbhks1+8ZeZMqNRnvkrqC2niZtNGkmZoDQpwhdVnawwCRCcKFlArlloqTHBO+mbCyAnRyj4Bbx0woskTmkC4Uv6s8HU9+hKzX6fJqqq936Vgk+B/jiJCDB+8Ursi6UocJfbgcalIW0fXxA5QkuCSQrS8QHRII4tiZm+QtVnmqAPHVToMYnaovJbBUnYpNNTrin6FWGUstAHRe8MWicekOJVzwhXPALf3vH++e2L77xXe2/e7L9+USmSTKbaeVfciqbw53D0xdHv4Ru4evzrAkTIiSogxkPn6eOR9WDn7uCB2wTzBRVELt4WBdYEHfxi9/7du7st7bj9+3fTw3fQkHe9ow/3u5fvpq2QvrCyBaorhBqxBdBE9YY7o/qBKh5Uw9bFigLEinLL/zjdmuDfif9R+NSx/OKjv3UMif6x/zHd8t13hYTW8b7ff9gUan4/Ojs7e9d3f09izaD3AHpz233XhxeQ7WOUfEzC8mOazz8GKfx714eUSfQeXszSj1H6cZZ/XBUuCTUe7M7e3rMW2enwz+/O3hVH3JS3L54+evl4Hxt00OxaJZmjZwVWATua82BW94CcQjoeqRBm8bmra4qzVRKUK9aiQnYKA0b6dhFeFWQvpQUSEnLRVMqo903BXryolAGmrgtFd005QfqU2F9Opj4ITkI40hQJ87B0KkVUV1NKCVlKifo14KhMANA11ZnKXTSUSYWpSqIMMpqdwwwq0QPbrVK/FPHtVMK//+v/4CQFo5p9ao/e4loVHlWhFYUHVls0BGKS9ujmj4qfKxVgdoFioA2Mlx1bsRWArEq6cfug/6j/tE8vnvWfwQMqJb5hppNyA4uqC3eaAF+bpGoOqsaLSH/UNxm5Ms2Fi9+azuewrNovThpQtpfOlljCoisuMolFQRnYUWl76GKVk/tnjUs0KI+iFpScBamjLayVVKT+mXlmZug98S1k1K4LZqTZNYjwyMC5rDG3gEpXYFifXghMOwvR/wOSIaGLgEzCoxWFYxINIa0FkD2pI+OlUvAqaFM+oEEUXoQwMx7i/OHJKuBM5eeCHKm2ZF720U2EO9KC9XZFs6gI+2M19Cb/xQIabP0Jtq8/4XZKQcQFGabZOBhaq2KF8SpgT81RYcDOUOhQa2ySN9krGCItELPICYlKr1IhYk9fRYBdOD1UQgWa5nYuw3wesqQvV8jzLem3WS4d1vrNcn9ObvXYGI/vvmjLE2vRWgAgLdY6GLSCQQqpU0vPLCGYVad8WtO5NqPtdBo5rtZXwbow+MGYR4eMgHvIlk2dD5qMSNQU5kwnIFQPLT+59FiIvlQo6IkKK3JENWsTBZlcRYfIqRqiCPt0MWjKhyoYsxaWbFQbym49F/srU5nYnXgtE4YSG6nm1t9yyCcNBiU0gIjISiNWS8NPkeOyQXnEYeaVxEceeLbSH/mSr6YaBEgbWUWLDKTQvOCYm4DpvqpiQdW8a9Fo7MHO9j1WbeKPryx7d/tez+YTUD5b0HkFolgZNFXf5DV9rLnL0xlQP2YyZw9sQlH4rtoHPZFeaKRuEw+ix/XdgZDTTy7WqUWPlGP2dYXJXd91ACSC6k6OGnipx3PUXuKza8Z31N5SgtvEIHaBj8EgEq/uG29vOqU7nZp9hvSUVJJ9Mxtwa9bUxl1j2M7rF5grnq7FBJyQCUkghxvP0yCkW9Qy8ytYDR1pWYHDPMVgI8bt5nogT6y2kVNepq5nJl01joH1jTUUZhrsWL5Ao85dcsk10sKWQ4exTQ6XohtwmYmASULb8tLPHJNdYO9/hXASVUDyeJtdfhnlfb+lvGh/l3u3DgTSvaox1JDDGsty7lZuHak51f5KFR82CY1ehKo/WuNtEjHKuPuYJG4txfddaTe+SPPoPV7Yjzd3+Tb3/zb2v//R7X/v3xsO7m0W6m/N/jeLsjCGTfQXvgF4tf3vnTvD3UHd/ndnuLOx//1M9r/76P4j7QGPjLHW52ExqjhCZNwncRoc4w9loAu/lynGQIMfGPhoGvY7nQMqS64b0NgFDcXKBQjO8wVasJ6swlI4k0LWgvwea+6WClZth+fAqqMVLwUrKjqOYYXc5aagnyXlotQnlxDIzOVhb4UsLF4xLMj8NMzJ+X/R161AfyzSpOmrCklgRz6QY0rk9pKs/S4jcbF92RjJv8pAHJ5ywlqInGrgJDSMpCoTu43YbaJUlFrKclV67+k23byI3IqXk4VqMkC31dhKyAvoT/eWLySDLEfnyDgiqECa4Q/H/oc/jP7h+egfDlD5dsvvWrN4VSzE/T9pQwXz71U2Uk0XP+ztumtVjfDY40RNNAFGvZZF04O1WYzhnPbj1J865MaiVljeLxNOjZTbnnXekIRmbe6IRtsImQ7ri2G/WPhZSHD4pxAqa/IWViWkBvZn4YklgH4tcBAut5RzoCFGu6aX9hpg6Ef4ptC2d+rg9J5Ukp5tThvhsmPM0jHqgcm/euLBQoYhIxfGdLxXjMlZst1FX/npMYYN9qaz8aA/2EWX7hewBLLxXbSixbfkD1u4xRpVbp6k26BPGBqevusLNkeBfLGN29Zo5auZe0x/8QH6IR+qEVC/1Ejw17VehbRhqn5WgyW+9QFTv6oeXDf9lGf99NMsEyZTRoHLNrvfkanCRfoWYjv/NlFlChQ6rKEKSKZdS1tKwjHTsZeHp2PNzfW3r95aVB4lyjwKT/2YnP8I131fWeFyEk4pwBAFpkOlCrwvQIjHGxllmlpAh+ehy/es3+KNEFReIfkk/9dRSTsDzhCflZJzGrHx8HYTX1gOHaGi5yHy94Nk/RZi2xZhjubEjygrN1iRYrzf4nGF5CQnxDnLjr3JhSe6IfSnMamKahqMbosTQ813oYr+IP1ohefkUenqtaGRx09eWF2p8xlTnNAK0k9Yam2wTD3FJ9FgswASX77kTsAFDdZSOioAK6xN+m668w5gkEmXOTysxry6Kq8URrpXbz14mFmucmKN94oRtns4qJQsgVkUnZvfvCzqwhm/HA3nCEoQHWlXpk/W5RwenhgZNUqA1VEoJbJJRn+IoaQGQahvbPJqew3DnZOQfG+/D4HXctgrOnvjjtCFHUKpvQ/M98due8jcZtgIEc8C3b1DM6PDpuf3oyoCwNOkEYnwKv+JEjYZxAUEO7gGtmuEHSYCNyJFdx5SZCxBZOhWAIWFoVtxHPGTZ6dLUdtgQNEFv3lBo2WgrxvI6yaCWmgqHfMrghTj2I5wmPPmUDSCZ9/ckx7CGuEI583Z+zlgc6LNnow1k2OUuCqBohVxAkbD1TPQ89FlLaTzCeG/zi80oi3fdCemaq7YinlTqbgQY09W+mqeKs0wwmhSrrWJ3t6oUYgQtYbVG6dwudnIXLawivdUAFqDMDIJYZ0gS0MxM+d5xjrwavN/Djt3RLeGfoAsP7CTFdyksaR1iy4y3rKAJViFSKLZs8oPAOgHyyFLPZQL0yTmSBh04guLCL3EVO4oKZzKrPK3AKUNhwvkBI8DNEv/J8vhtW5GLL00OWdohGWmeLcObFZDdA6S4x5S1bBd952IbdT8i9BgrfHl13TmpzsCoXgv34wrVyfYm6vcc7C7EL10Tyu8bbo26Q+uhlX5GVkHcFiFvyZkqHVtmqcZZwOs43ECxHr98u0bMsk/FFIG2j0ei0UtHmgBU3Ad4JwxERlolQMfqhyExrZcdFUujRQYGOAIqmF3axSmRk/cIyU+o/dTTaLQmeOAIqZjnCvvJBKMMfZbewJcXfrFsfaIpqrjocY5v03weFQ4YfVP/SjG+0FCBumCzL4SzprQKRGlYtSSY1E7nWVxfBqpbWCWSF25VqFeEqVkkRGiOb5Ml5QsaD9Zon0iXsQmP67KKTbpUKqlWBHQqxnIFpGFQqSR4+z61AFhstu9XK/jkz/MLtv4ZK2F1ABajNe21QAmXCSdsAlqdAMfSdBcMfFosoKyDU74SDstL6LlKmbNWciDiv2OyosRlcxggg6G5A8bfvsYdK4EdiO+6AoFWpQbrEYBpBVmNtRqSPNs4eMBL/s3x2A+oaKnebjUgnUjpglkqRAFpTKFLIhWeM8Qyi6rla2Pq/Cf8xdJESjIfITGfBpvp1hkMTrICNf5rj7IX+S/VlJSXFCMXyhC6D63aUkg9cipYxRrT5AU3FIPt4/qgYGO1Ojg7iIA0AhleTpdBXgwXun0JIrmfN80P6YQQVRo1DoIbd5Yi6AZt0o5w8qPmy+r8RU9p6+PyrMSlME7V7jeyRADWiepdzKQLWF5vrNmlhCivC8LaxuHUM4bEtTEbrbqiGIt8dv2cEtC+NKrk77K1NLpWrcO+dKk1xzTyorC4Vd4qnxLU4wkUlItAPpNlUKac2bhdAlaTSkuhW2sbAYkdb7xmv2yIKX4RbV2WQjgROEgw5mEcYpqjjLFq2sHQ5cRDivBle0nkKbVQg41fOs0yssVEfHsAghzZN3G7rvWw/0nL1/vs6e+Kt7X1pXLtzIewArbltKNMF2DQF8NlHS2ad1R5CexsTJqyI3O4MIDbkmDNIhZuJo2GDKrjtoSj4OK/kBV6H6NGlALTKfnFiNcr1LwdkFkt0vYtoooORUTTz4K7SoIYYNgatYVHKBheuR2rqMlhlc4ai9wg9TgsvGmxy8aXFutF+283pr+57Lk2kYeahTP5C31Fe9VqHVk3b66LYcamawgPnjwQIPpmeh6LUynQerMthKhY7IoyFqt37UzHBFj47AI1vWy4nWaLxv7SF3OYuhYiuknBhsILr0liVheYLufAOCkCeCkRWI1xMBkACm9bwTfaaqOFeX89tnLh3vPvIOnzzVD5vYTMS124i+iy9TDDkqbORFT8JdScd6oinkCojDupGuDQ5oaCPHqRmyE1F7NpWZ5LkywqhfYKHzhu+71IDttQQfmMqwIShOODVsXerlAMlaXgFGcFwR2XUBOBkbCE+KoKXU79SqRkj0YSFedNwdfnkVJ8RPhn9wY/kkdfgWeRv2XGjHCqzUj1uzS7WYzgjjKMHblcIC3WbYsHfgyOrfdG9KKCs+Y5Mjh+FSaI6rVwMDjFVDWstCy/T9roK/XNRqjpWaifdMXIrYWtFVyYDAWyssLKo5ZHWDwlILTkyUiUyrHyK8c75XUS13k9XC7OGOmDmgpXUTV2LoWDv9mYpho3I3EsKbqULYDOFtzXyA/AcgDGaowijPV6XgHr/YesR+Gy462cUACMaTMaoclqjhgz+kD+9vr6bsGa2IorgSZV5TkP6WuiqFNb+jxcAh9i7Q+EJa2sKOMt3dr8Xn/hIGnJBttMWwWTMg4FxUzIDLTbDgTtM2A/i/DZZpf1E8T6zvfnvfo5bODrvVQfL/Bq0oHeF+u8/M3wSpWCDBAoqqffpLeDpn8YgRUwUO9AuHTGyDgDxHvV2uQCPerpXC5HCUAekVgtaOClgCxcj1xjCpxj0vgklxQ0XS2xbcO6RqiXC+6sRDdYy4qjTSdDxNMheQC6CGloldfp5oppxb5WI+VW4+BXL27UutcA65zFw3o7S+l1Qv3eVzrgFCVnBV8ROlziOPqyJ8GVS4UpEW4Vpj11Q5DxXt1ctkeMRmrcavVpR9XryaGuIc59RDJkPsm0l5wPZmDmjSKNRPxgSp2veLJRLRupgpdMX5j/nKNmy+6wAYcdKuxu87czTrmxZV1DB3ifRcXwmFJ8azNA8krzyo0H+NeSUEBNZbAF0kmFwDUs84HtDSvimIls2t6fpUmjlYqXqpeizf3sybrtCbgVQX2hjv8yafu8PXW0e5+Uh+KOh9DgRhF26T8pEDUJKg1wyl8zItg2yWfiprhwCTl1DIhLrTH+GpHqKZy4O+qoyIS3U0twZLQxf5iukJ3+k09wVKb0OUaHmhm08q1PhTW1pZaxZcj60PJR4eX2shc0LZayjidvBhVD2CbFbQCFcPkekZTGWIHcNxFiALNiAZ+0h+MSklXHslnReGdAu5cGleENU9tUJlSXALtC+RmglXLcx62dXVEQLNykXfRs2DMOFiFqsDXMggFB6kAsczto/vBeFVEp6wT9IOFtSRGsGC9M5oF0FHowfAr5u7Q1KxYQC+MQIoEX258WP/IUHs1qKAIFaA9Gst0WYsy2FoeRCVojNsMM2GMDEf24NFRA6OH9SDHLWgmuF0N1/55FiK/2BOxN5DJ42rwxEuEhnP8LMvT84gd3RETiL+Q7wqpPDudlTE9nqDlBQ4wFGU/lFJ5gRr9iT+JAFfRiRi6PaQbrERSXGWETAxsITzyCqvYkCxOk7k8eu6RSvgvljO8zWEUQJD0PkRfj48vrcyLMMbCsYymgK/wPCVzv2qDRvFDued85vbKoeCqq5Cj3rkUMySdOkOkul4EyPQqCo7V6fkNwo78mpiztjCgDU25ODWXAUUy5P40Gn5ILD7wvtDhoxvF01DtCWBgdQGe446Ig3d4qW81UC7C2LnEmwyrgAswScPW8se10qrWtTUe6CV4tqpiQhYfhr27ZCeAVLMFFuCfZjyQDcxRNnflliAe3GvEPpVyXIX1UGkHaJOgagmvqEQVCWvzb/Q8hDcSyDGRsRacQBA6RslSVwaOOcZqgYXT5mViNpdOb6lSFa5Fxbg0R+FrrW6CogdgEa2xvqny0OjXyOM6GkhL1xPiu5NVFO5R/RSGJEGypu0NmwSJN46TCE3SAEmHLsslSgHAcIHVhOUfFZRGZ/3sixu2LNxIDviGq79M0TENBW4t5NEQpMgTXxJ0FHFU2wydrF63+oY/kzGT05kNFd+lrR29Gn0ZDa/iMgFUg8E0SjZ0fVVBJNFXNOEbC3awT1AWAsRkd3BFU34J9aAcuuAnDV3QMnTBjYYuaA5dcPXQ7XyCHheHbmdQQXQVTtY58Qw3k2HFhEPJGv99damgViowdVOZZuVWoneFeVyzfA/KcyEvSvXReBc1R6b2CAgAmbAnwYUiAiMZ4oAZlYpB0Q04mHnBhXow/LKwlmlBQelnZIZjvXzzh/3X6hCKSzu4+G0/CUAKhSGmLVVEzpWnvxnSGeF0n9a/clLD16iKcImmRdQskgGYZfGtGSni2KUJEB7pX8WnkK5xFOZ9HI+R5VS0C/+L1d21+v0+n88RJ0S6TNEMIE6mmiz3s2g6W71/L9Vk+LvldV+4EZDZggw98gkvFjj30KAGY1LRG/JS67YZJAgE0fLyIAzZRvcqmLC/DWswjeNngeX+UA9/lg31N1WEN3/7RhVu36TC7bUVbpsh5XDQGmPiipjFQ95jKV0PicZvt9vfdtYIqY0YaYa0qnEK/rAhrWJ/2qRUXzM6VCuh+/NqovFprYvfyEByeeRxjdWA/sqnjMkSHUVIlammaGxRDmrmMnh5QrcGitC+D+enYfdt/QMW6eIbMZj6W+ZFfFQj/gUtuIsEPfUkdVXt3TvCY0/Sn+KL/nGEhxNjENKFMYgO3ojVV6/MTzzjXgVUTgbvULHHWdvrR3PkZIze3QauaXMOL7mTjKUJQ0c7vsrivjekSqTeGQR0/wbZrlCKUnbaMXR9KLlUIlNiVD1KNaim6cQY2mO0pC/ioy6NBf6q9EAJPmIOIoROspTqo8DV9cZV+sRIJx42HxNpJZ25hxdzSNbmLS/MizErRmkex/XOUiN8sxH+tL0RVfov3AgYhb8AWmATeqhL8bVH4+wJ6Nw6JSwuZXHeWdbO1WmV88l66V9jOw5obRCFoybXUxma9IZrKUmn8+r105evvf3H37JpNOlTBv17+Oc+/aHnB/Rnh/5yAuV4QFkewNthfzCU+qwsjwC+0jIVzqkPXcILbbm8gILP1W8Qw7wMWJMxVHy/4m9ehXlP5Kl0Vihu5DlrUpTBPsqFMJl1Ezmhtjn1R2j/j5wManmk7uwC1WcwjeGIAVQ6ta+sW7JxZlhYkSjuCUoVk/Xm9dt9xQ0J1RIsTGJ1KjnswpogJ4SWs8xu6G1iyMhCSevX2J8ABaOK0E8/xTLCwFdzFc2JcsR0jhsW0OhpdBqRqzoRXBdQOcwx5hR1jzmjqnWk5MEGwUtUgAkTVGo0psNg4pxEBVmIJwSkb+2xYLgI46zguLsc4pdUjf4E2HDrL09ubaHyKiz9P2+71l8Qne6TKTHCFrcYaRy/LKp5le720MkgtJZbNoXOMtCzRQTtYotHHkaM3VEo1OkbQXedD2r6VAWXXT5gJeWe6PK06mJRnahi6B1tWTASsffSZArEpiKsYWXfyIe+cgEC7TdMHTnODg77+yhz9g9HvSHQ2f3D4eioZj4uQBqRXQNSecWprlaAtK8BpMZTYCsgj85PaAaXgjaFkhJgX+TN8FOo89TXNRBanF92IaatXKUKqbQrUkXusuYLeJKE733BIznAtoVHvlPy0wh1tWv19sk2YH2NBlWl2bBrcWNbGoV3Y6mzhv7nwm6L1it8op1ynapbnXX3Zpxa+Ft1TKZzb5kHq87DDkju+xRvFJ2WWmNbWqiVE8FcNYgAQnY8IQZYkdOfMi0lTUsZ3mBawl9tWriNUlhnkw45IeUnT4gAsG5OgALUZ4WVi05Zcp0wPXJB1JuMl4WqyRE3NuqZjtrkmFMR+VlbfVd0g6966JjANdPkaz0ze1OZZlWjCVSuZovLqvOWrq1VoAtUWeRsTaPuPtNWV5Q3vfmMg4w8g0EfJ3jXSABqGFfLSacbzZVEKqeCO9cnGx086a+7c6SwhkAs5VYxanBWFGe94QJyUjV5kR8GyOeVRgAZOqgrSvOsSrtkqx/oqUUDWf1VXAKr80A/rFJHeJZDO7BQ1PA5nnaE53blGZ5Q3jQYpOah3k84f5G+Smsr/dpjmcacSVexHttvOTQYcgzEd1eMqMdst7aHXqsi33ja2vj/2/j/+//F/9+DB4Phnc2a/a35/9OiP34+/3+DnXuD3Yb/vzv3Nv7/PpP/v2ciEigF9+iJCMUyxgfHB618rfU7nYcr4CiEIwbUjgjf+3xxmD3TWeSZTveAwkqXqeUcDLt8xOWygoKUuAijwwdfFO4SD9EBYGG2iXxcd1nxwZFIqHGR4K3QnHeOpehCMje/Y8aYPhgyfHYANUPrMzwjk7kZXrBIi5BDnvuJXhHwXtESpHURSiDtpUGwyjHeUsgtsG5ZDupYbms3AJx8FQOz6RfhtB4zmpx2A58YY93AQsmY6GQIMAFMDEPUA2CI7lUJWGpvAQsN23SxsKl19t/++t/+9te//u1//hv+/ev/sumAb5KTrTO6AsjTZJUEHJC73/meboQnOB9WgaBRtyTnbYZnchMfbYpSC5vcoyZb9TDXtYDahADi5ixF/RavKKZ8WHGQiEDCb2J1dofKYR8HTxT6Zz9Pv4+S4zjMO1eGlhWBlGVgZWWBwY7/CE3qEWD1YDAzyAfddQrp9F6YH0YtrgWFaIAiCU3xeIcfigWM9RjPtet2fzRWQn3l0NQKb2F0P5CER6oFEE9qwT5UDR8xNtDvy9rVgYaLx8qFf7cevVmgKEoA1Qw4Ylqkm38UnkSSo4Wa9kvy0Yj4oRmckE90suMPS0cfafhtekVCy8mz2g1hXNFRsqpcEVB0DwSlxSGAml0z0gxb8PPiFEvZj/EgDbE7LPAUPGUZi9cprW7pOa66scgKaBFmFGZWb0Wv0Yx64CCKuEK9bDZOdDcur+kuNuAMR7Q+MDALh2dH1u2xNaxBgGQZ1Ssu9fjQmkx/1mWxPkjp1rohUmPkBAb+dYW/1zQTVz7eFcBv56zqJttW4V8PUYB1qIP+wNSddi0iKkEfDRU89AQLRG646zZjMyUVqdRWfb9GNoE01u4l460E6xvRkBb9gNlMaFChDweJ5tqVKzJ4CA4x+QiFYrWwoXU8dGYVMPw4nGMCpFMXeKGCqPPIja5atyp4VPuyNUnWuhBTZ1V8nw0bu/lsPpvP5rP5bD6bz+az+Ww+m8/ms/lsPpvP5rP5bD6bz+az+Ww+m8/ms/lsPpvP5rP5bD6bz+az+Ww+m8/ms/lsPpvP5vOb+fxfTM36UABoAQA="
if __name__ == "__main__":
    main()
