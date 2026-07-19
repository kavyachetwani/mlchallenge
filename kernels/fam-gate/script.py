"""fam-gate (CPU): family-consistency STEPS 4-7.

Features per band pair (s, c) (band = 0.02 <= proxy q < 0.75, not accepted):
  q (proxy p), ce = CE(s, c) (base2, null if unscored), ce_max/mean/min = CE(c, m) over m in A(s), n_anchor,
  src_has_acc (c's source already has an accepted member of s), comp_ce_max = max CE(c, A(s')) for the competing S1 s'
  (other S1 with the highest q for c), comp_q = q(s', c), str_name_max, str_addr_max, hn_eq_any.
Model: XGBoost depth 4, 2-fold by S1 hash (the fam-pre `fold`), trained on clean-val band pairs with val labels.
Decode (primary, mirrors test delta editing): the proxy's accepted pairs stay; a band pair is added if its out-of-fold
probability >= 0.75, its record is not accepted by any S1, and it is the best add for that record.
(Secondary, full re-decode: OOF prob replaces q for band pairs, exclusivity + 0.75 over all pairs.)
GATE: >= +0.0003 US/India clean-val F0.5 on BOTH folds vs the proxy, singletons not worse.
If it passes: fit on all clean-val band pairs, apply to the test band, write family_prob_test.parquet (s1, m, prob) and a
delta-edited file on the submitted avg_ce4_v2h (France rows byte-identical), validator --check-ids.
Writes gate.json, progress.log, metrics.json (+ fam_delta_matching.tsv / fam_delta_candidate.tsv if the gate passes).
"""
import glob, json, os, resource, subprocess, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "mode": "PROXY"}
EPS = 1e-6
WBL, THR, GAIN = 0.6, 0.75, 0.0003
FORCE_TEST = True     # user decision 27 Sep: build fam_v1 despite the gate fail (+0.000137 < +0.0003)
FEATS = ["q", "ce", "ce_max", "ce_mean", "ce_min", "n_anchor", "src_has_acc", "comp_ce_max", "comp_q",
         "str_name_max", "str_addr_max", "hn_eq_any"]
XP = dict(max_depth=4, n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
          tree_method="hist", eval_metric="logloss", n_jobs=4)


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(sub, name):
    """Unique input file `name` under a path containing `sub`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if sub in p)
    assert len(h) == 1, (sub, name, h); return h[0]


def ids_str(df):
    """Cast id columns (s1, m) to Utf8."""
    return df.with_columns([pl.col(c).cast(pl.Utf8) for c in ("s1", "m") if c in df.columns])


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def rd(path):
    """Raw TSV reader (strings)."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)


def explode_lists(df, col):
    """(source1_entity_id, id-list) TSV frame -> (s1, m) pairs."""
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m")).explode("m")
            .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def f05_table(pred, truth, ids, beta=0.5):
    """Per-S1 F0.5 frame (s1, country, fold, nt, f)."""
    b2 = beta * beta
    p = pred.select("s1", "m").unique().with_columns(pl.lit(1).alias("_p"))
    t = truth.select("s1", "m").unique().with_columns(pl.lit(1).alias("_t"))
    j = p.join(t, on=["s1", "m"], how="full", coalesce=True)
    g = j.group_by("s1").agg(pl.col("_p").sum().alias("np"), pl.col("_t").sum().alias("nt"),
                             (pl.col("_p").is_not_null() & pl.col("_t").is_not_null()).sum().alias("tp"))
    return ids.join(g, on="s1", how="left").fill_null(0).with_columns(
        pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0).when(pl.col("tp") == 0).then(0.0)
        .otherwise((1 + b2) * pl.col("tp") / ((1 + b2) * pl.col("tp") + b2 * (pl.col("nt") - pl.col("tp")) + (pl.col("np") - pl.col("tp"))))
        .alias("f"))


def summarize(ft):
    """Mean F0.5 overall / per country / per fold / singletons from a per-S1 table."""
    r = {"all": float(ft["f"].mean()), "singletons": float(ft.filter(pl.col("nt") == 0)["f"].mean())}
    for c, f in ft.group_by("country").agg(pl.col("f").mean()).iter_rows():
        r[c] = float(f)
    for k, f in ft.group_by("fold").agg(pl.col("f").mean()).iter_rows():
        r[f"fold{k}"] = float(f)
    for k, c, f in ft.group_by("fold", "country").agg(pl.col("f").mean()).iter_rows():
        r[f"fold{k}_{c}"] = float(f)
    for k, f in ft.filter(pl.col("nt") == 0).group_by("fold").agg(pl.col("f").mean()).iter_rows():
        r[f"fold{k}_singletons"] = float(f)
    return r


def decode(pairs, col, thr):
    """Exclusivity (each record keeps its best S1), then threshold."""
    d = pairs.filter(pl.col(col) == pl.col(col).max().over("m"))
    return d.filter(pl.col(col) >= thr).select("s1", "m")


def delta_adds(band, col, thr, taken):
    """Band pairs with prob >= thr whose record is not already accepted; best S1 per record."""
    d = band.filter(pl.col(col) >= thr).join(taken.select(pl.col("m").alias("c")).unique(), on="c", how="anti")
    d = d.sort(col, descending=True).unique("c", keep="first")
    return d.select("s1", pl.col("c").alias("m"), pl.col(col).alias("prob"))


def features(band, anchors, cm):
    """Family features for band pairs from the scored (c, m) table."""
    own = (band.select("s1", "c").join(anchors, on="s1").join(cm, on=["c", "m"], how="left")
           .group_by("s1", "c").agg(pl.col("ce_cm").max().alias("ce_max"), pl.col("ce_cm").mean().alias("ce_mean"),
                                    pl.col("ce_cm").min().alias("ce_min")))
    comp = (band.filter(pl.col("s1c").is_not_null()).select("s1", "c", "s1c")
            .join(anchors.rename({"s1": "s1c"}), on="s1c").join(cm, on=["c", "m"], how="left")
            .group_by("s1", "c").agg(pl.col("ce_cm").max().alias("comp_ce_max")))
    return (band.join(own, on=["s1", "c"], how="left").join(comp, on=["s1", "c"], how="left")
            .with_columns(pl.col("qc").alias("comp_q")))


def main():
    """STEPS 4-7."""
    import xgboost as xgb
    # ---------------- clean val: proxy pairs, truth
    va = ids_str(pl.read_parquet(find("ber-dec-train", "val_scores.parquet"), columns=["s1", "m", "y", "p"]))
    cv = ids_str(pl.read_parquet(find("ber-ce-base2", "ce_val.parquet"), columns=["s1", "m", "ce"])).unique(["s1", "m"], keep="last")
    va = va.join(cv, on=["s1", "m"], how="left")
    va = va.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p"))
                         .otherwise(1 / (1 + (-(WBL * lg("p") + (1 - WBL) * lg("ce"))).exp())).alias("q"))
    vb = pl.read_parquet(find("fam-pre", "val_band.parquet"))
    ids = vb.select("s1", "country", "fold").unique()
    s1c = rd(find("dataset", "train_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country")
    seen = pl.concat([ids_str(pl.read_parquet(p, columns=["s1"])) for p in
                      [find("ber-ce-data/", "train.parquet"), find("ber-ce-data2", "train.parquet")]]).unique()
    ids = (va.select("s1").unique().join(seen, on="s1", how="anti").join(s1c, on="s1")
           .with_columns((pl.col("s1").hash(7) % 2).cast(pl.Int8).alias("fold")))
    va = va.join(ids.select("s1"), on="s1")
    truth = explode_lists(rd(find("dataset", "train_ground_truth.tsv")), "matched_entity_ids").join(ids.select("s1"), on="s1")
    acc = pl.read_parquet(find("fam-pre", "val_accepted.parquet"))
    base = summarize(f05_table(acc, truth, ids))
    M["proxy"] = base; log("proxy clean val", base)
    # ---------------- features + OOF
    van = pl.read_parquet(find("fam-pre", "val_anchor.parquet"))
    cmv = pl.read_parquet(find("fam-ce", "ce_cm_val.parquet")).select("c", "m", "ce_cm")
    vb = features(vb, van, cmv)
    X = vb.select(FEATS).to_numpy().astype(np.float32); y = vb["y"].to_numpy(); fo = vb["fold"].to_numpy()
    oof = np.zeros(len(y)); imp = {}
    from sklearn.metrics import roc_auc_score
    for k in (0, 1):
        tr, te = fo != k, fo == k
        mdl = xgb.XGBClassifier(**XP).fit(X[tr], y[tr])
        oof[te] = mdl.predict_proba(X[te])[:, 1]
        imp[f"fold{k}"] = dict(zip(FEATS, [round(float(v), 4) for v in mdl.feature_importances_]))
    vb = vb.with_columns(pl.Series("fam", oof))
    M["auc"] = {"q": round(roc_auc_score(y, vb["q"].to_numpy()), 5), "fam_oof": round(roc_auc_score(y, oof), 5)}
    # q-only XGB control (same folds) to separate "family evidence" from recalibration of q
    Xq = vb.select(["q", "ce"]).to_numpy().astype(np.float32); oofq = np.zeros(len(y))
    for k in (0, 1):
        tr, te = fo != k, fo == k
        oofq[te] = xgb.XGBClassifier(**XP).fit(Xq[tr], y[tr]).predict_proba(Xq[te])[:, 1]
    vb = vb.with_columns(pl.Series("ctl", oofq))
    # diagnostic: without the competing-S1 features (val has competitors for 36% of band pairs, test 71%)
    FN = [f for f in FEATS if not f.startswith("comp_")]
    Xn = vb.select(FN).to_numpy().astype(np.float32); oofn = np.zeros(len(y))
    for k in (0, 1):
        tr, te = fo != k, fo == k
        oofn[te] = xgb.XGBClassifier(**XP).fit(Xn[tr], y[tr]).predict_proba(Xn[te])[:, 1]
    vb = vb.with_columns(pl.Series("nocomp", oofn))
    M["auc"]["fam_nocomp_oof"] = round(roc_auc_score(y, oofn), 5)
    M["auc"]["q_ce_xgb_oof"] = round(roc_auc_score(y, oofq), 5)
    M["importance"] = imp; log("AUC", M["auc"], "importance", imp)
    # ---------------- decode + gate
    res = {}
    for col in ("fam", "ctl", "nocomp"):
        for thr in (0.7, 0.75, 0.8, 0.85):
            adds = delta_adds(vb, col, thr, acc)
            pred = pl.concat([acc, adds.select("s1", "m")])
            r = summarize(f05_table(pred, truth, ids))
            prec = adds.join(truth, on=["s1", "m"], how="semi").height / max(adds.height, 1)
            r.update({"added": adds.height, "added_precision": round(prec, 4),
                      "added_by_country": dict(adds.join(ids, on="s1").group_by("country").len().iter_rows())})
            res[f"delta_{col}_thr{thr}"] = r
            log("delta", col, thr, {k: (round(v - base.get(k, 0), 6) if isinstance(v, float) and k in base else v) for k, v in r.items()})
        # full re-decode variant
        full = va.select("s1", "m", "q").join(vb.select("s1", pl.col("c").alias("m"), col), on=["s1", "m"], how="left") \
            .with_columns(pl.coalesce(col, "q").alias("q2"))
        pred = decode(full, "q2", THR)
        r = summarize(f05_table(pred, truth, ids))
        r.update({"added": pred.join(acc, on=["s1", "m"], how="anti").height, "removed": acc.join(pred, on=["s1", "m"], how="anti").height})
        res[f"full_{col}_thr{THR}"] = r
    M["results"] = res
    prim = res[f"delta_fam_thr{THR}"]
    d = {k: prim[k] - base[k] for k in base}
    M["gate_delta"] = {k: round(v, 6) for k, v in d.items()}
    ok = d["fold0"] >= GAIN and d["fold1"] >= GAIN and d["singletons"] >= 0
    M["gate"] = "PASS" if ok else "FAIL"
    log("GATE", M["gate"], M["gate_delta"])
    json.dump(M, open(f"{W}/gate.json", "w"), indent=1, default=str)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
    vb.select("s1", pl.col("c").alias("m"), "y", "fold", "country", "q", pl.col("fam").alias("prob_oof"), pl.col("nocomp").alias("prob_oof_nocomp")).write_parquet(f"{W}/family_prob_val_oof.parquet")
    if not ok and not FORCE_TEST:
        M["status"] = "done_gate_fail"; return
    # ---------------- STEP 7: fit on all clean val, apply to test
    mdl = xgb.XGBClassifier(**XP).fit(X, y)
    tb = pl.read_parquet(find("fam-pre", "test_band.parquet"))
    tan = pl.read_parquet(find("fam-pre", "test_anchor.parquet"))
    cmt = pl.read_parquet(find("fam-ce", "ce_cm_test.parquet")).select("c", "m", "ce_cm")
    scored_c = cmt.select("c").unique()
    n_all = tb.height
    tb = features(tb.join(scored_c, on="c", how="semi"), tan, cmt)     # only band records the GPU reached
    mdl_n = xgb.XGBClassifier(**XP).fit(Xn, y)
    tb = tb.with_columns(pl.Series("prob", mdl.predict_proba(tb.select(FEATS).to_numpy().astype(np.float32))[:, 1]),
                         pl.Series("prob_nocomp", mdl_n.predict_proba(tb.select(FN).to_numpy().astype(np.float32))[:, 1]))
    tb.select("s1", pl.col("c").alias("m"), "prob", "prob_nocomp", "q").write_parquet(f"{W}/family_prob_test.parquet")
    log("test band", n_all, "scored", tb.height)
    sub_path = find("ber-france-v2", "matching_results_avg_ce4_v2h.tsv")
    cand_path = find("ber-france-v2", "candidate_pairs_avg_ce4_v2.tsv")
    acc_all = explode_lists(rd(sub_path), "matched_entity_ids")      # every country: exclusivity against the submission
    adds = delta_adds(tb, "prob", THR, acc_all)
    M["test"] = {"band": n_all, "band_scored": tb.height, "added": adds.height,
                 "added_by_country": dict(adds.join(tb.select("s1", "country").unique(), on="s1").group_by("country").len().iter_rows()),
                 "added_at_0.8": delta_adds(tb, "prob", 0.8, acc_all).height}
    log("test adds", M["test"])
    # delta-edit: rewrite only the lines of S1 that gain a pair
    add_map = {s: ms for s, ms in adds.group_by("s1").agg(pl.col("m")).iter_rows()}
    cand = explode_lists(rd(cand_path), "candidate_entity_ids")
    miss = adds.select("s1", "m").join(cand, on=["s1", "m"], how="anti")
    miss_map = {s: ms for s, ms in miss.group_by("s1").agg(pl.col("m")).iter_rows()}
    M["test"]["adds_not_in_candidates"] = miss.height

    def rewrite(src, dst, extra):
        """Copy src to dst line by line, appending extra ids to the lines of the S1 in `extra`."""
        n = 0
        with open(src, "r", newline="") as fi, open(dst, "w", newline="") as fo_:
            for i, line in enumerate(fi):
                if i > 0:
                    body = line.rstrip("\r\n"); end = line[len(body):]
                    s, _, lst = body.partition("\t")
                    if s in extra:
                        lst = ",".join([x for x in lst.split(",") if x] + list(extra[s])); line = f"{s}\t{lst}{end}"; n += 1
                fo_.write(line)
        return n
    M["test"]["lines_changed_matching"] = rewrite(sub_path, f"{W}/matching_results_fam_v1.tsv", add_map)
    M["test"]["lines_changed_candidate"] = rewrite(cand_path, f"{W}/candidate_pairs_fam_v1.tsv", miss_map)
    # France byte-identity check
    fr = set(rd(find("dataset", "test_source1.tsv")).filter(pl.col("country") == "France")["entity_id"].to_list())
    def fr_lines(p):
        """France lines of a TSV, as raw strings."""
        with open(p, newline="") as f:
            return [l for l in f if l.split("\t", 1)[0] in fr]
    M["test"]["france_identical"] = fr_lines(sub_path) == fr_lines(f"{W}/matching_results_fam_v1.tsv")
    val = find("ml-challenge", "validate_submission.py"); tdir = find("dataset", "test_source1.tsv").rsplit("/", 1)[0]
    r = subprocess.run(f"python {val} --matching {W}/matching_results_fam_v1.tsv --candidate {W}/candidate_pairs_fam_v1.tsv --test-dir {tdir} --check-ids",
                       shell=True, capture_output=True, text=True)
    M["test"]["validator_tail"] = (r.stdout + r.stderr)[-1500:]
    log("validator", M["test"]["validator_tail"])
    M["test"]["validator_pass"] = ("PASS" in r.stdout + r.stderr) and r.returncode == 0
    ctry = tb.select("s1", "country").unique()
    dr = {"name": "fam_v1", "base": "matching_results_avg_ce4_v2h.tsv", "removed": 0, "added": adds.height,
          "added_by_country": dict(adds.join(ctry, on="s1").group_by("country").len().iter_rows()),
          "s1_changed": adds["s1"].n_unique(),
          "s1_changed_by_country": dict(adds.join(ctry, on="s1").group_by("country").agg(pl.col("s1").n_unique()).iter_rows()),
          "added_prob_quantiles": {str(q): round(float(adds["prob"].quantile(q)), 4) for q in (0.1, 0.5, 0.9)},
          "candidate_pairs_added": miss.height, "france_identical": M["test"]["france_identical"],
          "validator_pass": M["test"]["validator_pass"], "val_estimate_delta_f05": M["gate_delta"]}
    json.dump(dr, open(f"{W}/diff_report.json", "w"), indent=1, default=str); M["diff_report"] = dr
    log("diff_report", dr)
    M["status"] = "done"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    M["runtime_s"] = round(time.time() - T0)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
