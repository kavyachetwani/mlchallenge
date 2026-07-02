"""s3-cv (STEP 2): learned stage-3 stacker over dec's uncertain band, 5-fold GroupKFold by S1 + LOCO + ablations.

Rows    = band pairs (0.02 <= p < 0.998) of CLEAN validation S1 (minus every S1 the small / base2 CE trained on).
Others  = confident pairs keep p (exactly as in the fixed blend).
Target  = y (label; never a feature).
Output  = OOF stacker prob -> merged with confident pairs -> his decode (exclusivity + threshold) -> macro F0.5
          over ALL clean validation S1 (singletons included); compared with the fixed w=0.6 logit blend (base CE).
Stage-2 source is CFG["s2"] (dec now; Path C's edit-dec later).
"""
from s3lib import *  # noqa: F401,F403  (inlined by build.py)

CFG = {"s2": os.environ.get("S3_S2", "dec"), "ces": ("ces", "ceb"), "w_blend": 0.6, "blend_ce": "ceb",
       "folds": 5, "seed": 0,
       "thrs": [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97]}
OUT = {"status": "started", "cfg": CFG}
CORE = ["lp", "lces", "lceb"]


def add_features(df, ces=("ces", "ceb")):
    """Score-only features for every pair of df (s1, m, p, <ces>). Context is within the S1 only.

    p context uses ALL stage-2 pairs of the S1 (same pair set exists on test); CE / blend context uses the
    S1's band pairs (the only pairs a CE scored, on val and test alike)."""
    band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
    d = df.with_columns(band.alias("inband"), lg("p").alias("lp"), *[lg(c).alias(f"l{c}") for c in ces])
    d = d.with_columns((CFG["w_blend"] * pl.col("lp") + (1 - CFG["w_blend"]) * pl.col(f"l{CFG['blend_ce']}")).alias("lbl"),
                       *[(pl.col("lp") - pl.col(f"l{c}")).abs().alias(f"dis_p_{c}") for c in ces])
    if len(ces) == 2:
        d = d.with_columns((pl.col(f"l{ces[0]}") - pl.col(f"l{ces[1]}")).abs().alias("dis_ce"))
    d = d.with_columns(pl.len().over("s1").alias("n_pairs"), pl.col("inband").sum().over("s1").alias("n_band"),
                       (pl.col("p") >= BAND[1]).sum().over("s1").alias("n_conf"))
    d = context(d, ["p"]).filter("inband")                       # p context over ALL pairs, then keep band rows
    return context(d, [*ces, "lbl"])                                  # CE / blend context over band pairs only


def context(d, cols):
    """Within-S1 rank (desc), margin to the next lower score, gap to the best, sum, for each score column."""
    for c in cols:
        s = pl.col(c)
        d = d.sort(["s1", c], descending=[False, True]).with_columns(
            s.rank("min", descending=True).over("s1").cast(pl.Float32).alias(f"cx_{c}_rank"),
            (s - s.shift(-1).over("s1")).fill_null(s).alias(f"cx_{c}_margin"),
            (s.max().over("s1") - s).alias(f"cx_{c}_gap"),
            s.sum().over("s1").alias(f"cx_{c}_sum"))
    return d


def feature_sets(cols):
    """Named feature subsets for the ablations."""
    ctx = [c for c in cols if c.startswith("cx_")] + ["n_pairs", "n_band", "n_conf"]
    base = ["lp", "lces", "lceb", "lbl", "dis_p_ces", "dis_p_ceb", "dis_ce"]
    return {"full": base + ctx,
            "no_ctx": base,
            "no_small": [c for c in base + ctx if "ces" not in c and c != "dis_ce"],
            "core_only": CORE}


def fit_predict(kind, Xtr, ytr, Xte, feats, depth=4, mono=True, seed=0):
    """Fit one stacker, return probabilities on Xte. kind: 'lr' (standardised logistic) or 'xgb'."""
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1], m
    import xgboost as xgb
    mc = tuple(1 if (mono and f in ("lp", "lces", "lceb", "lbl")) else 0 for f in feats)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=5, reg_lambda=1.0, tree_method="hist", n_jobs=4, random_state=seed,
                          monotone_constraints=mc, eval_metric="logloss")
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m


def oof(band, feats, kind, **kw):
    """5-fold GroupKFold by S1 out-of-fold stacker probabilities for the band rows."""
    from sklearn.model_selection import GroupKFold
    X = band.select(feats).to_numpy().astype(np.float32); y = band["y"].to_numpy()
    g = band["s1"].to_numpy(); pr = np.zeros(len(y), np.float32)
    for k, (tr, te) in enumerate(GroupKFold(CFG["folds"]).split(X, y, g)):
        assert len(set(g[tr]) & set(g[te])) == 0
        pr[te], _ = fit_predict(kind, X[tr], y[tr], X[te], feats, **kw)
    return pr


def merge_eval(va, band, prob, ids, truth, thrs=None, tag=""):
    """Band pairs take the stacker prob, confident pairs keep p; his decoder; macro F0.5 over all ids."""
    b = band.select("s1", "m", pl.Series("q", prob))
    d = va.join(b, on=["s1", "m"], how="left").with_columns(pl.coalesce("q", "p").alias("q"))
    assert d.height == va.height and d["q"].null_count() == 0
    best, rows = evaluate(d, ids, truth, thrs=thrs or CFG["thrs"])
    best["margin_lt_0.05"] = bucket_f05(d, ids, truth, best["thr"])
    if tag:
        log(f"  {tag}: " + ", ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in best.items()))
    return best, rows


def bucket_f05(d, ids, truth, thr):
    """Macro F0.5 on S1 whose top-2 dec p differ by < 0.05 (the ambiguous bucket)."""
    from ber.pipeline import decode
    from ber.metric import macro_f05
    sub = ids.filter(pl.col("amb"))
    r = macro_f05(decode(d.select("s1", "m", pl.col("q").alias("p")), thr, True), truth, sub.select("s1"))
    return r["f05"]


def loco(band, va, ids, truth, feats, kind, kw, src, tgt):
    """Fit on src-country band rows (thr from src OOF), apply to tgt; compare with the fixed blend on tgt."""
    ids_s = ids.filter(pl.col("country") == src); ids_t = ids.filter(pl.col("country") == tgt)
    bs = band.join(ids_s.select("s1"), on="s1"); bt = band.join(ids_t.select("s1"), on="s1")
    vs = va.join(ids_s.select("s1"), on="s1"); vt = va.join(ids_t.select("s1"), on="s1")
    ts_ = truth.join(ids_s.select("s1"), on="s1"); tt = truth.join(ids_t.select("s1"), on="s1")
    thr_s = merge_eval(vs, bs, oof(bs, feats, kind, **kw), ids_s, ts_)[0]["thr"]
    pr, _ = fit_predict(kind, bs.select(feats).to_numpy().astype(np.float32), bs["y"].to_numpy(),
                        bt.select(feats).to_numpy().astype(np.float32), feats, **kw)
    st_fixed = merge_eval(vt, bt, pr, ids_t, tt, thrs=[thr_s])[0]
    st_oracle = merge_eval(vt, bt, pr, ids_t, tt)[0]
    bl = blend_logit(vt, CFG["blend_ce"], CFG["w_blend"])
    thr_b = evaluate(blend_logit(vs, CFG["blend_ce"], CFG["w_blend"]), ids_s, ts_, thrs=CFG["thrs"], by=False)[0]["thr"]
    bl_fixed = evaluate(bl, ids_t, tt, thrs=[thr_b], by=False)[0]
    bl_oracle = evaluate(bl, ids_t, tt, thrs=CFG["thrs"], by=False)[0]
    r = {"src": src, "tgt": tgt, "stacker_thr_from_src": thr_s, "stacker_f05": st_fixed["f05"],
         "stacker_oracle": st_oracle["f05"], "blend_thr_from_src": thr_b, "blend_f05": bl_fixed["f05"],
         "blend_oracle": bl_oracle["f05"], "delta": st_fixed["f05"] - bl_fixed["f05"]}
    log(f"LOCO {src}->{tgt}:", r)
    return r


def cand_side_check(va):
    """Why candidate-side (across-S1) context is dropped: share of band pairs whose record has another S1 in view."""
    ts = pl.read_parquet(find(S2_SOURCES[CFG["s2"]][1]), columns=["s1", "m", "p"])
    r = {}
    for name, d in (("val", va), ("test", ts)):
        k = d.group_by("m").agg(pl.col("s1").n_unique().alias("k"))
        b = d.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])).join(k, on="m")
        r[name] = {"band_pairs_with_competing_s1": round(float((b["k"] > 1).mean()), 4), "mean_s1_per_m": round(float(k["k"].mean()), 3)}
    log("candidate-side visibility:", r)
    return r


def main():
    """STEP 2 end to end: baseline, LR, small XGB grid, ablations, LOCO, gate."""
    setup_his_code(BLOB)
    va, ids, truth = load_val(CFG["s2"], CFG["ces"])
    top = va.sort(["s1", "p"], descending=[False, True]).group_by("s1", maintain_order=True).agg(pl.col("p").head(2))
    top = top.with_columns((pl.col("p").list.get(0) - pl.col("p").list.get(1, null_on_oob=True).fill_null(0)).alias("mg"))
    ids = ids.join(top.select("s1", (pl.col("mg") < 0.05).alias("amb")), on="s1", how="left").with_columns(pl.col("amb").fill_null(False))
    log("clean ids", ids.height, "ambiguous (margin<0.05)", int(ids["amb"].sum()), "countries", ids.group_by("country").len().to_dicts())
    OUT["n"] = {"ids": ids.height, "pairs": va.height}
    band = add_features(va, CFG["ces"])
    assert band.select("s1", "m").unique().height == band.height
    assert band.height == va.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])).height
    sets = feature_sets(band.columns)
    assert all("y" not in f for f in sets.values()), "label used as a feature"
    nan = {c: band[c].null_count() + (band[c].is_nan().sum() if band[c].dtype in (pl.Float32, pl.Float64) else 0) for c in sets["full"]}
    log("band rows", band.height, "S1 with band pairs", band["s1"].n_unique(), "pos rate", round(band["y"].mean(), 4))
    log("NaN per feature:", nan); OUT["nan"] = nan; OUT["n"]["band"] = band.height
    try:
        OUT["cand_side"] = cand_side_check(va)
    except Exception:
        OUT["cand_side_error"] = traceback.format_exc(); log(OUT["cand_side_error"])

    R = OUT["cv"] = {}
    log("== baselines (same clean set) ==")
    R["dec_alone"] = merge_eval(va, band, band["p"].to_numpy(), ids, truth, tag="dec alone")[0]
    for c in ("ceb", "ces"):
        pb = sig(CFG["w_blend"] * band["lp"].to_numpy() + (1 - CFG["w_blend"]) * band[f"l{c}"].to_numpy())
        R[f"blend_{c}"] = merge_eval(va, band, pb, ids, truth, tag=f"fixed blend w=0.6 {c}")[0]
    base = R["blend_ceb"]["f05"]

    log("== first end-to-end: logistic regression on the logits ==")
    R["lr_core"] = merge_eval(va, band, oof(band, CORE, "lr"), ids, truth, tag="LR core logits")[0]
    log("== small XGB grid (full features) ==")
    grid = {}
    for depth in (3, 5):
        for mono in (True, False):
            k = f"xgb_full_d{depth}_{'mono' if mono else 'free'}"
            grid[k] = dict(depth=depth, mono=mono)
            R[k] = merge_eval(va, band, oof(band, sets["full"], "xgb", depth=depth, mono=mono), ids, truth, tag=k)[0]
    best_k = max(grid, key=lambda k: R[k]["f05"]); kw = grid[best_k]
    log("best XGB config", best_k, R[best_k]["f05"], "vs blend", base)
    log("== ablations (best config) ==")
    for name in ("no_ctx", "no_small", "core_only"):
        R[f"abl_{name}"] = merge_eval(va, band, oof(band, sets[name], "xgb", **kw), ids, truth, tag=f"ablation {name}")[0]
    OUT["best"] = {"config": best_k, "kw": kw, "feats": sets["full"], "f05": R[best_k]["f05"], "thr": R[best_k]["thr"],
                   "delta_vs_blend": R[best_k]["f05"] - base}
    pr = oof(band, sets["full"], "xgb", **kw)
    band.select("s1", "m", "y", "p", "ces", "ceb").with_columns(pl.Series("stack_oof", pr)).write_parquet(f"{W}/oof_band.parquet")
    _, m = fit_predict("xgb", band.select(sets["full"]).to_numpy().astype(np.float32), band["y"].to_numpy(),
                       band.select(sets["full"]).head(5).to_numpy().astype(np.float32), sets["full"], **kw)
    imp = m.get_booster().get_score(importance_type="gain")
    OUT["importance"] = sorted(((sets["full"][int(k[1:])], v) for k, v in imp.items()), key=lambda x: -x[1])
    log("gain importance:", OUT["importance"][:12])
    # disagreement cells: how often does the stacker flip the blend in the pairs he flagged
    b = band.with_columns(pl.Series("st", pr), pl.Series("bl", sig(0.6 * band["lp"].to_numpy() + 0.4 * band["lceb"].to_numpy())))
    cells = {"p<0.6&ceb>0.99": (pl.col("p") < 0.6) & (pl.col("ceb") > 0.99), "p>0.9&ceb<0.3": (pl.col("p") > 0.9) & (pl.col("ceb") < 0.3)}
    OUT["cells"] = {k: b.filter(v).select(pl.len().alias("n"), pl.col("y").mean().alias("true_rate"),
                                          pl.col("bl").mean().alias("blend_mean"), pl.col("st").mean().alias("stack_mean")).to_dicts()[0]
                    for k, v in cells.items()}
    log("disagreement cells:", OUT["cells"])

    log("== LOCO ==")
    OUT["loco"] = [loco(band, va, ids, truth, sets["full"], "xgb", kw, "US", "India"),
                   loco(band, va, ids, truth, sets["full"], "xgb", kw, "India", "US")]
    d = OUT["best"]["delta_vs_blend"]
    OUT["gate"] = {"cv_delta": d, "cv_pass": d >= 0.0005, "loco_pass": all(r["delta"] >= 0 for r in OUT["loco"])}
    OUT["gate"]["adopt"] = OUT["gate"]["cv_pass"] and OUT["gate"]["loco_pass"]
    log("GATE:", OUT["gate"])
    OUT["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["status"] = "error"; OUT["error"] = traceback.format_exc(); log(OUT["error"])
    finally:
        OUT["runtime_s"] = round(time.time() - T0)
        write_json(f"{W}/metrics.json", OUT)
        log("DONE", OUT["status"])
