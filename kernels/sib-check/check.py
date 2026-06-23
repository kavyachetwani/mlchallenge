"""sib-check: do sibling features add anything to Jivansh's real stage 2 (ber-decdup recipe)?

Input: the stage-2 feature tables that kavyachetwani/ta-regen-train saved (his code + --save_s2 patch; it
reproduced his 0.9872 test-like validation). They hold every stage-2 row BEFORE negative sampling, in the
exact order his sampler consumed them, with y, is_val and the sampler's hard flag.

A = his 99 stage-2 columns; B = A + the 9 unsupervised sibling features from sib-eda. Both are trained with
his XGBoost parameters, his easy-negative sampling replayed exactly (rng seed 1, rate 0.2, weight 5), the
same early-stopping set and his decoder grid, then scored with his macro_f05 on the same validation S1.
Sibling features use his full pre-filter neighbourhood (tok 15 ∪ dense 15 ∪ rdense 2) and no labels.
Virtual decoy copies (ci >= n23) get the features of their real record.
"""
import glob
import os

import numpy as np
import polars as pl

from eda import SIB_FEATS, find, load_neighbourhoods, log, make_nodes, md_table, sibling_features, auc

META = ["qi", "ci", "s1", "m", "y", "is_val", "hard", "country"]
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cpu", nthread=4,
                  eta=0.08, max_depth=0, grow_policy="lossguide", max_leaves=255, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, max_bin=256)       # his run.py XGB_PARAMS
NEG_RATE, SAMPLER_SEED = 0.2, 1                                                        # --neg_rate 0.2, collect(seed=1)
BATCH_S1 = 100_000


def sibling_table(root, qs, fr2en):
    """Sibling features keyed (qi, cr) for every candidate of every S1 in qs, computed in S1 batches."""
    s1 = pl.read_parquet(find(root, "train_s1n.parquet"), columns=["entity_id", "country", "name_core", "addr_clean", "addr_nums"])
    s23 = pl.read_parquet(find(root, "train_s23n.parquet"), columns=["entity_id", "name_core", "addr_clean", "addr_nums"])
    num0 = pl.col("addr_nums").str.split(" ").list.first().fill_null("").alias("num0")
    s1, s23 = s1.with_columns(num0), s23.with_columns(num0)
    nb_all = load_neighbourhoods(root, "train", qs)
    log("neighbourhood pairs for", len(qs), "S1:", nb_all.height)
    out = []
    for b in range(0, len(qs), BATCH_S1):
        sub = pl.Series(qs[b:b + BATCH_S1]).cast(pl.Int32).implode()
        d = make_nodes(s1, s23, nb_all.filter(pl.col("qi").is_in(sub)), fr2en)
        assert not {"y", "label", "is_match", "matched_any"} & set(d.columns), "sibling features must not see labels"
        d, _ = sibling_features(d)
        out.append(d.select("qi", pl.col("ci").alias("cr"), *SIB_FEATS))
        log("sibling batch", b // BATCH_S1, d.height, "nodes")
    return pl.concat(out), s23.height


def val_ids(root, ids_path, P):
    """Validation S1 ids of his split (B ∩ hash(13)%10==0), computed with the polars version his run used
    (written before polars was upgraded). Falls back to the S1 present in the parts if the hash disagrees."""
    s1 = pl.read_parquet(find(root, "train_s1n.parquet"), columns=["entity_id", "country"]).rename({"entity_id": "s1"})
    info = {}
    if os.path.exists(ids_path):
        ids = pl.read_parquet(ids_path).join(s1, on="s1", how="left")
        pv = P.filter("is_val").select("s1").unique()
        pt = P.filter(~pl.col("is_val")).select("s1").unique()
        info = {"hash_ids": ids.height, "val_s1_in_parts": pv.height,
                "val_parts_missing_from_ids": pv.join(ids, on="s1", how="anti").height,
                "train_parts_in_ids": pt.join(ids, on="s1", how="semi").height}
        if info["val_parts_missing_from_ids"] == 0 and info["train_parts_in_ids"] == 0:
            info["ids_source"] = "hash (consistent with saved is_val)"
            return ids, info
    ids = P.filter("is_val").select("s1").unique().join(s1, on="s1", how="left")
    info["ids_source"] = "FALLBACK: S1 present in parts (S1 without stage-2 candidates missing)"
    return ids, info


def matrices(P, cols):
    """Replay his collect(): easy-negative sampling on training rows chunk by chunk with one rng (seed 1)."""
    rng = np.random.default_rng(SAMPLER_SEED)
    Xtr, ytr, wtr = [], [], []
    for part in P.partition_by("part", maintain_order=True):
        tr = part.filter(~pl.col("is_val"))
        hard = tr["hard"].to_numpy()
        keep = hard | (rng.random(tr.height) < NEG_RATE)
        w = np.where(hard, 1.0, 1.0 / NEG_RATE).astype(np.float32)[keep]
        tr = tr.filter(pl.Series(keep))
        Xtr.append(tr.select(cols).to_numpy().astype(np.float32)); ytr.append(tr["y"].to_numpy().astype(np.float32)); wtr.append(w)
    va = P.filter("is_val")
    return Xtr, ytr, wtr, va.select(cols).to_numpy().astype(np.float32), va["y"].to_numpy().astype(np.float32)


def fit(Xtr, ytr, wtr, Xva, yva, cols, tag):
    """His fit_xgb: QuantileDMatrix, 1500 rounds, early stopping 100 on validation logloss."""
    import xgboost as xgb
    dtr = xgb.QuantileDMatrix(np.concatenate(Xtr), np.concatenate(ytr), weight=np.concatenate(wtr), feature_names=cols,
                              max_bin=XGB_PARAMS["max_bin"])
    dva = xgb.QuantileDMatrix(Xva, yva, feature_names=cols, ref=dtr)
    bst = xgb.train(XGB_PARAMS, dtr, num_boost_round=1500, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=100)
    p = bst.inplace_predict(Xva, iteration_range=(0, bst.best_iteration + 1))
    imp = sorted(bst.get_score(importance_type="total_gain").items(), key=lambda x: -x[1])
    log(tag, "best_iter", bst.best_iteration)
    return p, bst.best_iteration, imp


def evaluate(va, ids, truth, tag):
    """His tune_decoder grid (threshold x exclusivity + decode_f05), plus fixed thr 0.75 + excl (his chosen)."""
    from ber.metric import macro_f05
    from ber.pipeline import decode, decode_f05
    grid = [(float(t), e) for e in (False, True) for t in list(np.arange(0.2, 0.96, 0.05)) + [0.97, 0.98, 0.99]]
    best = (-1, None)
    for thr, excl in grid + [("f05", False), ("f05", True)]:
        pred = decode_f05(va, excl) if thr == "f05" else decode(va, thr, excl)
        f = macro_f05(pred, truth, ids)["f05"]
        if f > best[0]:
            best = (f, (thr, excl))
    res = {}
    for name, (thr, excl) in [("tuned", best[1]), ("fixed_0.75_excl", (0.75, True))]:
        pred = decode_f05(va, excl) if thr == "f05" else decode(va, thr, excl)
        r = macro_f05(pred, truth, ids, by="country")
        rb = macro_f05(pred, truth, ids, by="bucket")
        hp = pred.join(va.select("s1", "m", "y", "n_tset"), on=["s1", "m"], how="left").filter(pl.col("n_tset") >= 93)
        res[name] = {"thr": thr, "excl": excl, "f05": r["f05"], "singletons": r["f05_singletons"], "matched": r["f05_matched"],
                     **{f"f05_{c}": f for c, f, _ in r["by"].iter_rows()},
                     **{f"f05_margin_{c}": f for c, f, _ in rb["by"].iter_rows()},
                     "n_pred": pred.height, "hard_pred": hp.height, "hard_precision": float(hp["y"].mean()) if hp.height else None,
                     "precision": pred.join(va.select("s1", "m", "y"), on=["s1", "m"]).select(pl.col("y").cast(pl.Float64).mean()).item()}
        log(tag, name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res[name].items()})
    return res


def run(root, ids_path, report_path, out_dir, metrics):
    """Sibling features for his stage-2 rows, A vs B retrain, report."""
    import json
    from ber.features import FR_EQUIV
    from ber.io import find_dataset_dir, read_ground_truth
    fr2en = {}
    for en, frs in FR_EQUIV.items():
        for fr in frs:
            fr2en.setdefault(fr, en)
    parts = sorted(glob.glob(os.path.join(root, "**", "s2feat_train", "part_*.parquet"), recursive=True)) or \
        sorted(glob.glob(os.path.join(root, "**", "part_*.parquet"), recursive=True))
    cols_a = json.load(open(find(root, "cfg.json")))["cols"]
    log("parts", len(parts), "his stage-2 columns", len(cols_a))
    P = pl.concat([pl.read_parquet(p).with_columns(pl.lit(i, pl.Int16).alias("part")) for i, p in enumerate(parts)])
    n_rows = P.height
    metrics["rows"] = {"total": n_rows, "val": int(P["is_val"].sum()), "s1": P["s1"].n_unique()}
    log("stage-2 rows", metrics["rows"])

    # ---- sibling features (unsupervised) joined on the real record
    qs = np.sort(P["qi"].unique().to_numpy()).astype(np.int32)
    SF, n23 = sibling_table(root, qs, fr2en)
    P = P.with_columns(pl.when(pl.col("ci") >= n23).then(pl.col("ci") - n23).otherwise(pl.col("ci")).cast(pl.Int32).alias("cr"))
    P = P.with_columns(pl.col("qi").cast(pl.Int32)).join(SF, on=["qi", "cr"], how="left", maintain_order="left")
    assert P.height == n_rows, "join changed the stage-2 row count"
    cov = float(P["n_sib90"].is_not_null().mean())
    metrics["sib_join_coverage"] = cov
    metrics["dup_rows"] = int((P["ci"] >= n23).sum())
    log("sibling join coverage", round(cov, 5), "dup rows", metrics["dup_rows"])
    P = P.with_columns([pl.col(c).fill_null(-1) for c in SIB_FEATS])
    P.filter("is_val").select("qi", "cr", "s1", "m", "y", *SIB_FEATS).write_parquet(f"{out_dir}/val_sib_features.parquet")

    # ---- validation ids, truth, margin buckets (per S1: g_mix margin over competing S1s of its top-p1 candidate)
    ids, info = val_ids(root, ids_path, P)
    metrics["val_ids"] = info
    log("val ids", info)
    edges = read_ground_truth(find_dataset_dir(os.path.dirname(glob.glob(os.path.join(root, "**", "dataset", "train"), recursive=True)[0])))
    truth = edges.filter(pl.col("s1").is_in(ids["s1"].implode()))
    top = (P.filter("is_val").sort("p1", descending=True).group_by("s1", maintain_order=True).first()
           .select("s1", pl.when(pl.col("g_mix_margin_c") / 100 < 0.05).then(pl.lit("lt0.05")).otherwise(pl.lit("ge0.05")).alias("bucket")))
    ids = ids.join(top, on="s1", how="left").with_columns(pl.col("bucket").fill_null("no_cand"))

    # ---- A vs B
    cols_b = cols_a + SIB_FEATS
    va_base = P.filter("is_val").select("s1", "m", "y", "n_tset")
    res = {}
    for tag, cols in [("A", cols_a), ("B", cols_b)]:
        Xtr, ytr, wtr, Xva, yva = matrices(P, cols)
        if tag == "A":
            metrics["train_rows_after_sampling"] = int(sum(map(len, ytr)))
            log("train rows after sampling", metrics["train_rows_after_sampling"], "(his log: 2608872)")
        p, it, imp = fit(Xtr, ytr, wtr, Xva, yva, cols, tag)
        del Xtr, ytr, wtr
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        va = va_base.with_columns(pl.Series("p", p))
        va.select("s1", "m", "y", "p").write_parquet(f"{out_dir}/val_scores_{tag}.parquet")
        res[tag] = {"best_iter": it, "logloss": float(-np.mean(yva * np.log(pc) + (1 - yva) * np.log(1 - pc))),
                    "auc": auc(yva, p), **evaluate(va, ids, truth, tag)}
        if tag == "B":
            tot = sum(v for _, v in imp)
            res[tag]["sib_gain_share"] = {c: round(v / tot, 5) for c, v in imp if c in SIB_FEATS}
            res[tag]["sib_rank"] = {c: i + 1 for i, (c, _) in enumerate(imp) if c in SIB_FEATS}
    metrics["A"], metrics["B"] = res["A"], res["B"]
    dA, dB = res["A"]["tuned"], res["B"]["tuned"]
    adopt = (dB["f05"] - dA["f05"] >= 0.001) and (dB["singletons"] >= dA["singletons"])
    metrics["decision"] = {"delta_f05_tuned": dB["f05"] - dA["f05"],
                           "delta_f05_fixed": res["B"]["fixed_0.75_excl"]["f05"] - res["A"]["fixed_0.75_excl"]["f05"],
                           "delta_singletons_tuned": dB["singletons"] - dA["singletons"], "adopt_B": adopt}

    # ---- report
    R = ["# sib-check: sibling features on his real stage 2 (ber-decdup recipe, regenerated by ta-regen-train)\n",
         f"Rows: {metrics['rows']}; sibling join coverage {cov:.4f}; virtual dup rows {metrics['dup_rows']}; "
         f"train rows after replayed sampling {metrics['train_rows_after_sampling']} (his log 2,608,872). "
         f"Val ids: {info}. Both models: his XGB params on CPU hist, same rows, same early-stopping set.\n",
         "## Decision\n", "\n".join(f"- {k}: {v}" for k, v in metrics["decision"].items()) + "\n",
         "Rule: adopt B only if tuned F0.5 improves by >= 0.001 and singletons are not worse.\n", "## Results\n"]
    keys = ["thr", "excl", "f05", "singletons", "matched", "f05_US", "f05_India", "f05_margin_lt0.05", "f05_margin_ge0.05",
            "precision", "n_pred", "hard_pred", "hard_precision"]
    rows = []
    for tag in ("A", "B"):
        for dec in ("tuned", "fixed_0.75_excl"):
            r = res[tag][dec]
            rows.append({"model": tag, "decoder": dec, **{k: r.get(k) for k in keys}})
    tab = pl.DataFrame([{k: (v if isinstance(v, (int, float)) else str(v)) for k, v in r.items()} for r in rows])
    R.append(md_table(tab, 5) + "\n")
    R.append(f"Validation logloss A {res['A']['logloss']:.5f} / B {res['B']['logloss']:.5f} "
             f"(rel. {1 - res['B']['logloss'] / res['A']['logloss']:+.2%}); AUC A {res['A']['auc']:.5f} / B {res['B']['auc']:.5f}; "
             f"best_iter A {res['A']['best_iter']} / B {res['B']['best_iter']}.\n")
    R.append("Sibling feature gain share / rank in B: " + ", ".join(
        f"{c} {res['B']['sib_gain_share'].get(c, 0)} (#{res['B']['sib_rank'].get(c, '-')})" for c in SIB_FEATS) + "\n")
    R.append("margin bucket = per S1, g_mix_margin_c/100 of its top-p1 stage-2 candidate (<0.05 = contested record).\n")
    open(report_path, "w").write("\n".join(R))
    log("DECISION", metrics["decision"])
