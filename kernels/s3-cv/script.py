"""s3-cv (STEP 2): learned stage-3 stacker over dec's uncertain band, 5-fold GroupKFold by S1 + LOCO + ablations.

Rows    = band pairs (0.02 <= p < 0.998) of CLEAN validation S1 (minus every S1 the small / base2 CE trained on).
Others  = confident pairs keep p (exactly as in the fixed blend).
Target  = y (label; never a feature).
Output  = OOF stacker prob -> merged with confident pairs -> his decode (exclusivity + threshold) -> macro F0.5
          over ALL clean validation S1 (singletons included); compared with the fixed w=0.6 logit blend (base CE).
Stage-2 source is CFG["s2"] (dec now; Path C's edit-dec later).
"""
"""Stage-3 stacker over the uncertain band of Jivansh's dec two-stage model (shared code for s3-repro / s3-cv / s3-test).

Inputs are score tables only (no text, no country as a feature, no ids as features):
  stage-2 p       CFG["s2"] source: val_scores (s1, m, y, p) + test_scores (s1, m, p)  <- single switch for Path C
  small CE        jvmusic/ber-cescore-dec  work/ce_val.parquet, work/ce_test.parquet   (model trained on ber-ce-data)
  base CE         jvmusic/ber-ce-base2     work/ce_val.parquet, work/ce_test.parquet   (ber-ce-base continued on
                                                                                         ber-ce-data2 -> data + data2 S1)
  French CE       jvmusic/ber-ce-fr-train  work/ce_test.parquet (France test band only; override, never a feature)
His src/ber (unmodified) supplies decode (exclusivity + threshold), macro_f05 and write_id_lists.

CLEAN validation = validation S1 minus every S1 any used CE trained on (ber-ce-data [+ ber-ce-data2]).
"""
import glob, json, os, resource, sys, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
BAND = (0.02, 0.998)
EPS = 1e-6
_LOGF = None
# stage-2 score sources: name -> (val glob, test glob). Path C adds an entry and flips CFG["s2"].
S2_SOURCES = {
    "dec": ("notebooks/jvmusic/ber-dec-train/**/val_scores.parquet", "notebooks/jvmusic/ber-dec-test/**/test_scores.parquet"),
    "edit": ("notebooks/kavyachetwani/edit-dec-train/**/val_scores.parquet", "notebooks/kavyachetwani/edit-dec-test/**/test_scores.parquet"),
}
CE_SOURCES = {    # name -> (kernel dir, [ber-ce-data* datasets whose train.parquet S1 the model saw])
    "ces": ("ber-cescore-dec", ["ber-ce-data"]),
    "ceb": ("ber-ce-base2", ["ber-ce-data", "ber-ce-data2"]),
}


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    global _LOGF
    if _LOGF is None:
        _LOGF = open(f"{W}/progress.log", "a")
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    _LOGF.write(line + "\n"); _LOGF.flush()


def find(pattern, required=True):
    """Unique path under /kaggle/input for a recursive glob (error if required and missing/ambiguous)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    hits = sorted(set(hits))
    if required and len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: {hits}")
    return hits[0] if hits else None


def setup_his_code(blob):
    """Extract his unmodified src/ber from the embedded tarball and import it."""
    import base64, io, subprocess, tarfile
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz").extractall(W)
    subprocess.run("pip install -q sparse_dot_topn indic_transliteration rapidfuzz polars xgboost scikit-learn >/dev/null 2>&1", shell=True)
    sys.path.insert(0, f"{W}/code/src")
    import ber.pipeline, ber.metric, ber.io  # noqa: F401
    log("his src/ber imported from", ber.pipeline.__file__)


def lg(c):
    """Polars logit of a probability column, clipped like his blend.py."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def sig(x):
    """numpy sigmoid."""
    return 1 / (1 + np.exp(-x))


def assert_unique(df, name):
    """No duplicate (s1, m) pairs."""
    n, u = df.height, df.select("s1", "m").unique().height
    assert n == u, f"{name}: {n - u} duplicate (s1, m)"


def load_ce(name, split):
    """CE scores (s1, m, <name>) from a kernel's work dir, split in {val, test}."""
    kdir, _ = CE_SOURCES[name]
    p = find(f"notebooks/jvmusic/{kdir}/**/ce_{split}.parquet")
    d = pl.read_parquet(p, columns=["s1", "m", "ce"]).rename({"ce": name})
    assert_unique(d, f"{name} {split}")
    log(f"CE {name} {split}: {p} rows {d.height} NaN {d[name].null_count()}")
    return d


def ce_train_s1(names):
    """Union of S1 that the given CEs trained on (from ber-ce-data*/train.parquet)."""
    sets = []
    for ds in sorted({d for n in names for d in CE_SOURCES[n][1]}):
        p = find(f"datasets/jvmusic/{ds}/**/train.parquet")
        s = pl.read_parquet(p, columns=["s1"]).unique()
        log(f"CE training S1 from {ds}: {s.height}")
        sets.append(s)
    return pl.concat(sets).unique() if sets else pl.DataFrame({"s1": []}, schema={"s1": pl.Utf8})


def train_country():
    """Train S1 -> country (reporting breakdown only, never a feature)."""
    from ber.io import find_dataset_dir, read_source
    dd = find_dataset_dir(os.path.dirname(os.path.dirname(find("dataset/train/train_ground_truth.tsv"))))
    return read_source(os.path.join(dd, "train", "train_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country"), dd


def load_val(s2="dec", ces=("ces", "ceb")):
    """Validation pairs (s1, m, y, p, <ce...>) + clean S1 ids + truth. CE non-null exactly on the band."""
    from ber.io import read_ground_truth
    va = pl.read_parquet(find(S2_SOURCES[s2][0]), columns=["s1", "m", "y", "p"])
    assert_unique(va, "val_scores")
    log(f"val_scores ({s2}) rows {va.height} S1 {va['s1'].n_unique()} pos rate {va['y'].mean():.4f}")
    for c in ces:
        n0 = va.height
        va = va.join(load_ce(c, "val"), on=["s1", "m"], how="left")
        assert va.height == n0
        band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
        nb = va.filter(band).height; hit = va.filter(pl.col(c).is_not_null()).height
        miss = va.filter(band & pl.col(c).is_null()).height; out = va.filter(~band & pl.col(c).is_not_null()).height
        log(f"  join {c}: band pairs {nb}, with CE {hit}, band missing CE {miss}, CE outside band {out}")
    tr_c, dd = train_country()
    excl = ce_train_s1(ces)
    ids_all = va.select("s1").unique()
    ids = ids_all.join(excl, on="s1", how="anti")
    log(f"val S1 {ids_all.height}; seen by CE training {ids_all.height - ids.height}; CLEAN {ids.height}")
    assert ids.join(excl, on="s1").height == 0, "CE-training S1 in the clean set"
    ids = ids.join(tr_c, on="s1", how="left")
    assert ids["country"].null_count() == 0
    va = va.join(ids.select("s1"), on="s1")
    truth = read_ground_truth(dd).join(ids.select("s1"), on="s1")
    log(f"clean val pairs {va.height}, truth edges {truth.height}, singletons {ids.height - truth['s1'].n_unique()}")
    return va, ids, truth


def blend_logit(df, ce, w):
    """His blend: band pairs (CE present) -> sigmoid(w*logit(p) + (1-w)*logit(ce)); others keep p."""
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg(ce))).exp())
    return df.with_columns(pl.when(pl.col(ce).is_null()).then(pl.col("p")).otherwise(b).alias("q"))


def evaluate(pairs, ids, truth, col="q", thrs=None, by=True):
    """His decode (exclusivity + threshold) + macro_f05 over ALL ids. Returns (best row, table of all thr)."""
    from ber.pipeline import decode
    from ber.metric import macro_f05
    thrs = thrs or [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    d = pairs.select("s1", "m", pl.col(col).alias("p"))
    rows = []
    for t in thrs:
        r = macro_f05(decode(d, t, True), truth, ids.select("s1", "country", "bucket") if "bucket" in ids.columns
                      else ids.select("s1", "country"), by="country" if by else None)
        row = {"thr": t, "f05": r["f05"], "sing": r["f05_singletons"], "matched": r["f05_matched"]}
        if by:
            row.update({f"f05_{c}": f for c, f in zip(r["by"]["country"], r["by"]["f"])})
        rows.append(row)
    best = max(rows, key=lambda x: x["f05"])
    return best, rows


def write_json(path, obj):
    """json dump that tolerates numpy / polars scalars."""
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------------- run-specific code ----------------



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


BLOB = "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"

if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["status"] = "error"; OUT["error"] = traceback.format_exc(); log(OUT["error"])
    finally:
        OUT["runtime_s"] = round(time.time() - T0)
        write_json(f"{W}/metrics.json", OUT)
        log("DONE", OUT["status"])
