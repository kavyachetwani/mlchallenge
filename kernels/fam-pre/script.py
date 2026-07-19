"""fam-pre (CPU): family-consistency STEP 1 (anchors / band / (c, m) export) and STEP 2 (string pre-test).

Proxy blend (PROXY mode; the submitted avg_ce4 inputs are not readable): q = sigmoid(0.6 logit(dec p) + 0.4 logit(base2 CE))
where base2 scored the pair, else dec p. Clean val = ber-dec-train val S1 minus every S1 in ber-ce-data / ber-ce-data2.
Decode = exclusivity (each record keeps its best S1) then threshold 0.75 (the proxy's best); must reproduce 0.98942.

Val:  accepted = proxy decode;  A(s) = accepted pairs with q >= 0.95;  B(s) = 0.02 <= q < 0.75, not accepted.
Test: accepted = submitted file (ber-france-v2 matching_results_avg_ce4_v2h.tsv), US/India S1 only;
      A(s) = accepted pairs with proxy q >= 0.95 where q exists, else every accepted pair;
      B(s) = proxy-scored (dec-test3) pairs with 0.02 <= q < 0.75, not accepted.
Competing S1 s' of a band record c: the other S1 with the highest q for c (val: among clean val S1; test: all US/India S1).
(c, m) pairs to score on GPU: m in A(s) and m in A(s').

Pre-test: string sims of c to A(s) (rapidfuzz token_set name, token_sort address, house number equal to any member);
2-fold (S1 hash) logistic [logit q] vs [logit q, feats], AUC on clean-val band candidates, per country.
Writes val_band / test_band / val_cm / test_cm / val_anchor / test_anchor parquet, pretest.json, progress.log, metrics.json.
"""
import glob, json, os, re, resource, subprocess, sys, time, traceback, unicodedata

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "mode": "PROXY"}
EPS = 1e-6
WBL, THR, ANCH, LO = 0.6, 0.75, 0.95, 0.02


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(sub, name):
    """Unique input file `name` under a path containing `sub`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if sub in p)
    assert len(h) == 1, (sub, name, h); return h[0]


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def blend(df):
    """Proxy blend q from p and ce (ce null -> p)."""
    b = 1 / (1 + (-(WBL * lg("p") + (1 - WBL) * lg("ce"))).exp())
    return df.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("q"))


def decode(pairs, col, thr):
    """Exclusivity (each record keeps its best S1), then threshold."""
    d = pairs.filter(pl.col(col) == pl.col(col).max().over("m"))
    return d.filter(pl.col(col) >= thr).select("s1", "m")


def macro_f05(pred, truth, ids, beta=0.5):
    """Challenge macro F0.5 over ids (s1, country); returns overall + per-country dict."""
    b2 = beta * beta
    p = pred.select("s1", "m").unique().with_columns(pl.lit(1).alias("_p"))
    t = truth.select("s1", "m").unique().with_columns(pl.lit(1).alias("_t"))
    j = p.join(t, on=["s1", "m"], how="full", coalesce=True)
    g = j.group_by("s1").agg(pl.col("_p").sum().alias("np"), pl.col("_t").sum().alias("nt"),
                             (pl.col("_p").is_not_null() & pl.col("_t").is_not_null()).sum().alias("tp"))
    d = ids.join(g, on="s1", how="left").fill_null(0).with_columns(
        pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0).when(pl.col("tp") == 0).then(0.0)
        .otherwise((1 + b2) * pl.col("tp") / ((1 + b2) * pl.col("tp") + b2 * (pl.col("nt") - pl.col("tp")) + (pl.col("np") - pl.col("tp"))))
        .alias("f"))
    out = {"all": round(float(d["f"].mean()), 6)}
    for c, f in d.group_by("country").agg(pl.col("f").mean()).iter_rows():
        out[c] = round(float(f), 6)
    return out


def ids_str(df):
    """Cast id columns (s1, m) to Utf8."""
    return df.with_columns([pl.col(c).cast(pl.Utf8) for c in ("s1", "m") if c in df.columns])


def rd(path, cols):
    """Raw TSV reader (strings)."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=cols)


def fold_s(s):
    """Lower-case, accent-free."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower()


NUM = re.compile(r"\b\d{1,6}\b")


def records(split):
    """All S2/S3 records of a split: entity_id, src, text (name | address), name, addr (folded), hn (first number)."""
    d = find("dataset", f"{split}_source1.tsv").rsplit("/", 1)[0]
    parts = []
    for k in (2, 3):
        r = rd(f"{d}/{split}_source{k}.tsv", ["entity_id", "business_name", "business_address"]).with_columns(pl.lit(k, pl.Int8).alias("src"))
        parts.append(r)
    s1 = rd(f"{d}/{split}_source1.tsv", ["entity_id", "business_name", "business_address", "country"])
    return s1, pl.concat(parts)


def prep(df):
    """Add text / folded name / folded address / house number columns."""
    df = df.with_columns((pl.col("business_name") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    nm = [fold_s(x) for x in df["business_name"].to_list()]
    ad = [fold_s(x) for x in df["business_address"].fill_null("").to_list()]
    hn = [(NUM.search(x).group(0) if NUM.search(x) else None) for x in ad]
    return df.with_columns(pl.Series("nm", nm), pl.Series("ad", ad), pl.Series("hn", hn, dtype=pl.Utf8))


def build(tag, pairs, accepted, ids):
    """pairs (s1, m, q, [y], ce) of one split restricted to ids; accepted (s1, m). Returns band, anchors, cm frames."""
    acc = accepted.join(pairs.select("s1", "m", "q"), on=["s1", "m"], how="left")
    anchors = acc.filter(pl.col("q").is_null() | (pl.col("q") >= ANCH)).select("s1", "m")
    band = pairs.filter((pl.col("q") >= LO) & (pl.col("q") < THR)).join(accepted, on=["s1", "m"], how="anti")
    # competing S1: the other S1 with the highest q for the same record
    comp = (band.select(pl.col("m").alias("c"), pl.col("s1").alias("own"))
            .join(pairs.select(pl.col("m").alias("c"), pl.col("s1").alias("s1c"), pl.col("q").alias("qc")), on="c")
            .filter(pl.col("s1c") != pl.col("own")).sort("qc", descending=True)
            .unique(["c", "own"], keep="first").rename({"own": "s1"}))
    band = band.rename({"m": "c"}).join(comp, on=["c", "s1"], how="left")
    na = anchors.group_by("s1").len("n_anchor")
    band = band.join(na, on="s1", how="left").with_columns(pl.col("n_anchor").fill_null(0))
    cm_own = band.select("c", "s1").join(anchors, on="s1").select("c", "m")
    cm_comp = band.filter(pl.col("s1c").is_not_null()).select("c", pl.col("s1c").alias("s1")).join(anchors, on="s1").select("c", "m")
    cm = pl.concat([cm_own, cm_comp]).unique().filter(pl.col("c") != pl.col("m"))
    log(tag, "accepted", accepted.height, "anchors", anchors.height, "band", band.height, "band S1", band["s1"].n_unique(),
        "band with competing S1", band["s1c"].is_not_null().sum(), "cm own", cm_own.height, "cm comp", cm_comp.height, "cm unique", cm.height)
    return band, anchors, cm


def string_feats(band, anchors, rec):
    """Max/mean rapidfuzz sims of c to its own S1's anchors + house number equal to any anchor."""
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Indel  # noqa: F401 (ensures modern rapidfuzz)
    from rapidfuzz.process import cpdist
    j = (band.select("s1", "c").join(anchors, on="s1")
         .join(rec.select(pl.col("entity_id").alias("c"), pl.col("nm").alias("nc"), pl.col("ad").alias("ac"), pl.col("hn").alias("hc")), on="c")
         .join(rec.select(pl.col("entity_id").alias("m"), pl.col("nm").alias("nmm"), pl.col("ad").alias("am"), pl.col("hn").alias("hm")), on="m"))
    sn = cpdist(j["nc"].to_list(), j["nmm"].to_list(), scorer=fuzz.token_set_ratio, workers=-1)
    sa = cpdist(j["ac"].to_list(), j["am"].to_list(), scorer=fuzz.token_sort_ratio, workers=-1)
    j = j.with_columns(pl.Series("sn", sn, dtype=pl.Float32), pl.Series("sa", sa, dtype=pl.Float32),
                       (pl.col("hc").is_not_null() & (pl.col("hc") == pl.col("hm"))).cast(pl.Int8).alias("hn_eq"))
    f = j.group_by("s1", "c").agg(pl.col("sn").max().alias("str_name_max"), pl.col("sn").mean().alias("str_name_mean"),
                                  pl.col("sa").max().alias("str_addr_max"), pl.col("sa").mean().alias("str_addr_mean"),
                                  pl.col("hn_eq").max().alias("hn_eq_any"))
    return band.join(f, on=["s1", "c"], how="left")


def src_feat(band, accepted, rec):
    """Does c's source (S2/S3) already have an accepted member for the S1."""
    sm = rec.select(pl.col("entity_id").alias("m"), "src")
    has = accepted.join(sm, on="m").select("s1", "src").unique().with_columns(pl.lit(1, pl.Int8).alias("src_has_acc"))
    return (band.join(sm.rename({"m": "c"}), on="c", how="left").join(has, on=["s1", "src"], how="left")
            .with_columns(pl.col("src_has_acc").fill_null(0)))


def pretest(vb):
    """2-fold logistic AUC [logit q] vs [logit q + string feats], overall and per country."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    d = vb.with_columns(lg("q").alias("lq")).with_columns(
        [pl.col(c).fill_null(-1) for c in ("str_name_max", "str_name_mean", "str_addr_max", "str_addr_mean", "hn_eq_any")])
    d = d.with_columns((pl.col("n_anchor") > 0).cast(pl.Int8).alias("has_anchor"))
    base = ["lq"]; full = base + ["str_name_max", "str_name_mean", "str_addr_max", "str_addr_mean", "hn_eq_any", "has_anchor"]
    y = d["y"].to_numpy(); fo = d["fold"].to_numpy(); ctry = d["country"].to_numpy()
    res = {"n": int(len(y)), "pos": int(y.sum())}
    for name, cols in (("p_only", base), ("p_plus_str", full)):
        X = d.select(cols).to_numpy().astype(float); oof = np.zeros(len(y))
        for k in (0, 1):
            tr, te = fo != k, fo == k
            sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(max_iter=500).fit(sc.transform(X[tr]), y[tr])
            oof[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        r = {"auc": round(roc_auc_score(y, oof), 5)}
        for k in (0, 1):
            r[f"auc_fold{k}"] = round(roc_auc_score(y[fo == k], oof[fo == k]), 5)
        for c in np.unique(ctry):
            mk = ctry == c
            r[f"auc_{c}"] = round(roc_auc_score(y[mk], oof[mk]), 5)
        res[name] = r; log("pretest", name, r)
    # anchor-having subset only (the idea only applies there)
    mk = d["n_anchor"].to_numpy() > 0
    res["share_with_anchor"] = round(float(mk.mean()), 4)
    for c in ("str_name_max", "str_addr_max", "hn_eq_any"):
        res[f"mean_{c}_pos"] = round(float(d.filter(pl.col("y") == 1)[c].mean()), 3)
        res[f"mean_{c}_neg"] = round(float(d.filter(pl.col("y") == 0)[c].mean()), 3)
    return res


def main():
    """STEP 1 + STEP 2."""
    subprocess.run("pip install -q 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    # ---------------- validation
    va = ids_str(pl.read_parquet(find("ber-dec-train", "val_scores.parquet"), columns=["s1", "m", "y", "p"]))
    cv = ids_str(pl.read_parquet(find("ber-ce-base2", "ce_val.parquet"), columns=["s1", "m", "ce"])).unique(["s1", "m"], keep="last")
    n0 = va.height; va = blend(va.join(cv, on=["s1", "m"], how="left")); assert va.height == n0
    seen = pl.concat([ids_str(pl.read_parquet(p, columns=["s1"])) for p in
                      [find("ber-ce-data/", "train.parquet"), find("ber-ce-data2", "train.parquet")]]).unique()
    s1tr, rtr = records("train")
    ids = (va.select("s1").unique().join(seen, on="s1", how="anti")
           .join(s1tr.select(pl.col("entity_id").alias("s1"), "country"), on="s1"))
    va = va.join(ids.select("s1"), on="s1")
    gt = rd(find("dataset", "train_ground_truth.tsv"), None)
    log("gt columns", gt.columns)
    gcol = [c for c in gt.columns if c != "source1_entity_id"][0]
    truth = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col(gcol).str.split(",").alias("m")).explode("m")
             .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).join(ids.select("s1"), on="s1"))
    log("clean val S1", ids.height, "pairs", va.height, "truth pairs", truth.height)
    acc_v = decode(va, "q", THR)
    M["repro"] = {f"thr{THR}": macro_f05(acc_v, truth, ids), "thr0.8": macro_f05(decode(va, "q", 0.8), truth, ids),
                  "clean_val_s1": ids.height}
    log("reproduction", M["repro"])
    va = va.join(ids, on="s1").with_columns((pl.col("s1").hash(7) % 2).cast(pl.Int8).alias("fold"))
    vb, van, vcm = build("val", va.select("s1", "m", "q", "ce"), acc_v, ids)
    vb = vb.join(va.select("s1", pl.col("m").alias("c"), "y", "p", "country", "fold"), on=["s1", "c"], how="left")
    rtr = prep(rtr.join(pl.concat([vb.select(pl.col("c").alias("entity_id")), van.select(pl.col("m").alias("entity_id"))]).unique(), on="entity_id"))
    vb = src_feat(string_feats(vb, van, rtr), acc_v, rtr)
    M["val_counts"] = {c: {"band": int(n), "band_pos": int(p_), "band_S1": int(s)} for c, n, p_, s in
                       vb.group_by("country").agg(pl.len(), pl.col("y").sum(), pl.col("s1").n_unique()).iter_rows()}
    M["val_counts"]["anchors"] = van.height; M["val_counts"]["cm_pairs"] = vcm.height
    M["val_band_q_hist"] = {str(k): [int(a), int(b)] for k, a, b in vb.with_columns(pl.col("q").cut([0.1, 0.25, 0.5]).alias("b"))
                            .group_by("b").agg(pl.len(), pl.col("y").sum()).sort("b").iter_rows()}
    log("val counts", M["val_counts"], M["val_band_q_hist"])
    M["pretest"] = pretest(vb)
    tx = rtr.select("entity_id", "t")
    vcm = vcm.join(tx.rename({"entity_id": "c", "t": "a"}), on="c").join(tx.rename({"entity_id": "m", "t": "b"}), on="m")
    vb.write_parquet(f"{W}/val_band.parquet"); van.write_parquet(f"{W}/val_anchor.parquet"); vcm.write_parquet(f"{W}/val_cm.parquet")
    acc_v.write_parquet(f"{W}/val_accepted.parquet")
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1)
    del rtr, s1tr
    # ---------------- test
    s1te, rte = records("test")
    tec = s1te.select(pl.col("entity_id").alias("s1"), "country")
    usin = tec.filter(pl.col("country") != "France")
    log("test countries", tec.group_by("country").len().sort("country").rows())
    ts = ids_str(pl.read_parquet(find("ber-dec-test3", "test_scores.parquet"), columns=["s1", "m", "p"])).join(usin.select("s1"), on="s1")
    ct = ids_str(pl.read_parquet(find("ber-ce-base2", "ce_test.parquet"), columns=["s1", "m", "ce"])).unique(["s1", "m"], keep="last")
    n0 = ts.height; ts = blend(ts.join(ct, on=["s1", "m"], how="left")); assert ts.height == n0
    sub = rd(find("ber-france-v2", "matching_results_avg_ce4_v2h.tsv"), None)
    acc_t = (sub.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
             .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).join(usin.select("s1"), on="s1"))
    log("test US/IN proxy pairs", ts.height, "with CE", ts["ce"].is_not_null().sum(), "submitted US/IN accepted", acc_t.height,
        "accepted with proxy q", acc_t.join(ts, on=["s1", "m"]).height)
    tb, tan, tcm = build("test", ts.select("s1", "m", "q", "ce"), acc_t, usin)
    tb = tb.join(ts.select("s1", pl.col("m").alias("c"), "p"), on=["s1", "c"], how="left").join(usin, on="s1")
    rte = prep(rte.join(pl.concat([tb.select(pl.col("c").alias("entity_id")), tan.select(pl.col("m").alias("entity_id"))]).unique(), on="entity_id"))
    tb = src_feat(string_feats(tb, tan, rte), acc_t, rte)
    M["test_counts"] = {c: {"band": int(n), "band_S1": int(s)} for c, n, s in tb.group_by("country").agg(pl.len(), pl.col("s1").n_unique()).iter_rows()}
    M["test_counts"]["anchors"] = tan.height; M["test_counts"]["cm_pairs"] = tcm.height
    M["test_band_q_hist"] = {str(k): int(a) for k, a in tb.with_columns(pl.col("q").cut([0.1, 0.25, 0.5]).alias("b")).group_by("b").len().sort("b").iter_rows()}
    tx = rte.select("entity_id", "t")
    tcm = tcm.join(tx.rename({"entity_id": "c", "t": "a"}), on="c").join(tx.rename({"entity_id": "m", "t": "b"}), on="m")
    M["test_cm_by_qfloor"] = {str(fl): int(tcm.join(pl.concat([tb.filter(pl.col("q") >= fl).select("c", "s1").join(tan, on="s1").select("c", "m"),
                                                            tb.filter((pl.col("q") >= fl) & pl.col("s1c").is_not_null()).select("c", pl.col("s1c").alias("s1")).join(tan, on="s1").select("c", "m")]).unique(),
                                                  on=["c", "m"]).height) for fl in (0.02, 0.05, 0.1, 0.2)}
    log("test counts", M["test_counts"], M["test_band_q_hist"], M["test_cm_by_qfloor"])
    tb.write_parquet(f"{W}/test_band.parquet"); tan.write_parquet(f"{W}/test_anchor.parquet"); tcm.write_parquet(f"{W}/test_cm.parquet")
    acc_t.write_parquet(f"{W}/test_accepted.parquet")
    M["status"] = "done"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    M["runtime_s"] = round(time.time() - T0)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
