"""edit-quick (STEP 1): do language-agnostic edit-type features help dec's stage 2?

Data: ta-regen-train v2 stage-2 shards (ber-big recipe, B slice, pre-sampling) + dec's 7 decoy features
recomputed with Jivansh's code (word odds on slice C) + the edit features from edit.py.
Arms: BASE = shard features + dec features; EDIT = BASE + edit features.
Evaluations: 3-fold GroupKFold CV by S1, the OOV test (dec word odds zeroed at evaluation), LOCO US<->India
with (a) all features and (b) without p1_*, hard pairs (n_tset >= 93), test-like density (s2dup shards).
Then the edit features on the dec test pairs: distributions per country and France examples.
Everything is logged to progress.log; metrics.json is rewritten after every step (and in a finally block).
"""
import gc
import glob
import json
import os
import resource
import sys
import time

import numpy as np
import polars as pl

W = "/kaggle/working"
OUT = W
T0 = time.time()
M = {"status": "running"}
DEC_COLS = ["dec_n_extra", "dec_n_missing", "dec_extra_min", "dec_extra_sum", "dec_missing_min", "dec_missing_sum",
            "num_first_signed"]
LEX_COLS = ["dec_extra_min", "dec_extra_sum", "dec_missing_min", "dec_missing_sum"]     # the word-odds features
P1_COLS = ["p1", "p1_rank_q", "p1_gap_q", "p1_sum_q", "p1_n50_q", "p1_rank_c", "p1_gap_c", "p1_sum_c", "p1_n30_c",
           "p1_margin_q", "p1_margin_c"]
NON_FEATURES = {"qi", "ci", "cr", "s1", "m", "y", "is_val", "hard", "country", "p_s2", "fold", "es", "grp"}
NEG_RATE = 0.2          # dec's negative sampling
CHUNK = 500_000         # pairs per edit-feature chunk


def log(*a):
    """Timestamped progress line with elapsed minutes and peak RSS, to stdout and progress.log."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:6.1f}m rss<={rss:5.1f}GB | " + " ".join(map(str, a))
    print(line, flush=True)
    with open(f"{OUT}/progress.log", "a") as f:
        f.write(line + "\n")


def save_metrics():
    """Rewrite metrics.json (called after every step so a crash keeps what was measured)."""
    M["runtime_min"] = round((time.time() - T0) / 60, 1)
    json.dump(M, open(f"{OUT}/metrics.json", "w"), indent=1, default=str)


def find(pattern):
    """First file under /kaggle/input matching a recursive glob (fails loudly if missing)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"missing input {pattern}"
    return hits[0]


# ---------------------------------------------------------------------------------------------- data
def load_train():
    """Normalised train records, split masks (his hashes, default polars), ground truth, stage-2 shards."""
    from ber.io import read_ground_truth, find_dataset_dir
    cols = ["entity_id", "country", "name_core", "addr_clean", "addr_words", "addr_nums"]
    s1n = pl.read_parquet(find("ber-block-train/**/train_s1n.parquet"), columns=cols)
    s23n = pl.read_parquet(find("ber-block-train/**/train_s23n.parquet"), columns=cols)
    log("train s1n", s1n.shape, "s23n", s23n.shape, "polars", pl.__version__)
    hs = s1n.select((pl.col("entity_id").hash(11) % 1000).alias("h"), (pl.col("entity_id").hash(17) % 1000).alias("d"),
                    ((pl.col("entity_id").hash(13) % 10) == 0).alias("v"))
    h, dr = hs["h"].to_numpy(), hs["d"].to_numpy()
    B = (h >= 450) & (h < 900) & (dr >= 190)          # ber-big: frac .45/.45, drop .19
    C = h >= 900                                      # dec's odds slice (no drop in dec)
    dd = find_dataset_dir(os.path.dirname(find("dataset/train/train_ground_truth.tsv")).rsplit("/", 1)[0])
    edges = read_ground_truth(dd)
    parts = sorted(glob.glob("/kaggle/input/**/ta-regen-train/**/s2feat_train/part_*.parquet", recursive=True))
    dparts = sorted(glob.glob("/kaggle/input/**/ta-regen-train/**/s2dup_train/part_*.parquet", recursive=True))
    P = pl.read_parquet(parts)
    log("s2feat shards", len(parts), P.shape, "s2dup shards", len(dparts))
    n_dup = P.select("s1", "m").is_duplicated().sum()
    assert n_dup == 0, f"{n_dup} duplicate (s1, m) in s2feat"
    ids = s1n.filter(pl.Series(B)).select(pl.col("entity_id").alias("s1"), "country")
    in_b = P.select("s1").unique().join(ids, on="s1", how="anti").height
    vchk = P.select("s1", "is_val").unique().join(
        s1n.select(pl.col("entity_id").alias("s1"), pl.Series("v", hs["v"])), on="s1")
    M["data"] = {"s1n": s1n.height, "s23n": s23n.height, "B_s1": ids.height, "C_s1": int(C.sum()),
                 "shard_pairs": P.height, "shard_s1": P["s1"].n_unique(), "shard_s1_not_in_B": in_b,
                 "is_val_hash_mismatch": int((vchk["is_val"] != vchk["v"]).sum()), "polars": pl.__version__}
    log("B S1", ids.height, "shard S1", P["s1"].n_unique(), "shard S1 outside B", in_b,
        "is_val mismatches", M["data"]["is_val_hash_mismatch"])
    assert in_b == 0, "shard S1 outside the recomputed B slice: hash / polars version mismatch"
    D = pl.read_parquet(dparts) if dparts else None
    if D is not None:
        log("s2dup", D.shape)
    save_metrics()
    return s1n, s23n, B, C, edges, P, D, ids


def gather_pairs(qi, cr, s1n, s23n):
    """Pair frame for edit.py: S1 side from s1n[qi], candidate side from s23n[cr], grp = S1 country."""
    a = s1n[qi]
    b = s23n[cr]
    return pl.DataFrame({"grp": a["country"], "a_name": a["name_core"], "b_name": b["name_core"],
                         "a_addr": a["addr_clean"], "b_addr": b["addr_clean"], "a_words": a["addr_words"],
                         "b_words": b["addr_words"], "a_nums": a["addr_nums"], "b_nums": b["addr_nums"]})


def edit_block(U, s1n, s23n, pool, tag, keep_tokens=False):
    """Edit features for unique pairs U (qi, cr) in CHUNK-sized pieces, with NaN rates and timings."""
    import edit as E
    idf, idf_n = E._idf_table(pool)
    log(tag, "idf table", idf.shape, "groups", idf_n.to_dicts())
    qi, cr = U["qi"].to_numpy(), U["cr"].to_numpy()
    out = []
    for s in range(0, len(qi), CHUNK):
        t = time.time()
        d = gather_pairs(qi[s:s + CHUNK], cr[s:s + CHUNK], s1n, s23n)
        out.append(E.edit_features(d, idf, idf_n, jobs=4, keep_tokens=keep_tokens))
        log(tag, f"edit chunk {s // CHUNK + 1}/{(len(qi) + CHUNK - 1) // CHUNK}", d.height, f"{time.time() - t:.0f}s")
        del d
        gc.collect()
    F = pl.concat(out)
    nan = {c: round(float(F[c].is_nan().mean()), 4) for c in E.FEATURES if F[c].is_nan().any()}
    log(tag, "edit features", F.shape, "NaN rates", nan)
    M.setdefault("edit_nan_rates", {})[tag] = nan
    return pl.concat([U, F], how="horizontal")


def fit_odds(C_mask, s1n_ids, s23n_ids, s1_core, s23_core, edges, tag):
    """His fit_decoy_odds: word log-odds on slice C (candidates tok<=20 / dense<=20 / rdense<=2), + FR_EQUIV."""
    import ber.features as bf
    keep = pl.Series(np.where(C_mask)[0]).cast(pl.Int32).implode()
    parts = []
    for f, rk, cap in [("ber-block-train/**/train_cand.parquet", "tok_rank", 20),
                       ("ber-dense2/**/train_dense.parquet", "dense_rank", 20),
                       ("ber-dense2/**/train_dense_rev.parquet", "rdense_rank", 2)]:
        parts.append(pl.scan_parquet(find(f)).filter(pl.col("qi").is_in(keep) & (pl.col(rk) <= cap))
                     .select(pl.col("qi").cast(pl.Int32), pl.col("ci").cast(pl.Int32)).collect())
    pr = pl.concat(parts).unique()
    pr = pr.with_columns(s1n_ids.gather(pr["qi"]).alias("s1"), s23n_ids.gather(pr["ci"]).alias("m"),
                         s1_core.gather(pr["qi"]).alias("na"), s23_core.gather(pr["ci"]).alias("nb"))
    pr = pr.join(edges.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["s1", "m"], how="left").with_columns(
        pl.col("y").fill_null(0))
    odds = bf.fit_token_odds(pr["na"].to_list(), pr["nb"].to_list(), pr["y"].to_numpy(), jobs=4)
    odds = {k: bf.add_french_equivalents(t) for k, t in odds.items()}
    log(tag, "odds fitted on", pr.height, "pairs, pos", int(pr["y"].sum()), {k: v.height for k, v in odds.items()},
        "most decoy-like:", odds["extra"].sort("score").head(10)["token"].to_list())
    M.setdefault("odds", {})[tag] = {"pairs": pr.height, **{k: v.height for k, v in odds.items()}}
    return odds


def dec_block(U, odds, s1n, s23n, tag):
    """His decoy_features (7 columns) for pairs U (qi, cr) with the given word odds."""
    import ber.features as bf
    bf.TOK_ODDS = odds
    qi, cr = U["qi"].to_numpy(), U["cr"].to_numpy()
    out = []
    for s in range(0, len(qi), 1_000_000):
        a, b = s1n[qi[s:s + 1_000_000]], s23n[cr[s:s + 1_000_000]]
        na_ = a["addr_nums"].str.split(" ").list.first().fill_null("").str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
        nb_ = b["addr_nums"].str.split(" ").list.first().fill_null("").str.extract(r"^(\d+)").cast(pl.Float64, strict=False).to_numpy()
        f = bf.decoy_features(a["name_core"], b["name_core"], na_, nb_)
        out.append(pl.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}))
    F = pl.concat(out).select(DEC_COLS)
    log(tag, "dec features", F.shape, {c: round(float(F[c].mean()), 3) for c in DEC_COLS[2:6]})
    return F


# ---------------------------------------------------------------------------------------------- model
def xgb_params():
    """His XGB_PARAMS (stage 2), on the GPU when there is one."""
    import shutil
    return dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                device="cuda" if shutil.which("nvidia-smi") else "cpu", eta=0.08, max_depth=0,
                grow_policy="lossguide", max_leaves=255, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0, max_bin=256, seed=0)


def sample_train(rows, hard, seed):
    """His easy-negative sampling on training rows: hard rows kept (w 1), easy negatives kept with prob
    NEG_RATE (w 1/NEG_RATE). Returns (kept row indices, weights)."""
    rng = np.random.default_rng(seed)
    h = hard[rows]
    keep = h | (rng.random(len(rows)) < NEG_RATE)
    return rows[keep], np.where(h[keep], 1.0, 1.0 / NEG_RATE).astype(np.float32)


def fit(X, y, tr_rows, w, es_rows, cols, tag):
    """Fit XGBoost with early stopping (100) on es_rows (never the evaluated rows); returns (booster, it)."""
    import xgboost as xgb
    t = time.time()
    dtr = xgb.QuantileDMatrix(X[tr_rows], y[tr_rows], weight=w, feature_names=cols, max_bin=256)
    des = xgb.QuantileDMatrix(X[es_rows], y[es_rows], feature_names=cols, ref=dtr)
    bst = xgb.train(xgb_params(), dtr, num_boost_round=1500, evals=[(des, "es")], early_stopping_rounds=100,
                    verbose_eval=False)
    log(tag, "train", len(tr_rows), "es", len(es_rows), "cols", len(cols), "best_iter", bst.best_iteration,
        "es_logloss", round(bst.best_score, 5), f"{time.time() - t:.0f}s")
    del dtr, des
    return bst, bst.best_iteration


def predict(bst, it, X):
    """Probabilities with the early-stopped number of trees."""
    return bst.inplace_predict(X, iteration_range=(0, it + 1)).astype(np.float32)


def logloss(y, p):
    """Mean binary log loss."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, p):
    """ROC AUC (rank based); nan if one class is missing."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def evaluate(pairs, ids, truth, tag, bucket=None):
    """Macro F0.5 with his decoders: decode_f05 (excl) and the best threshold of his grid (excl on/off).
    pairs: (s1, m, y, p, n_tset); ids: (s1, country) = every S1 of the evaluated population."""
    from ber.pipeline import decode, decode_f05
    from ber.metric import macro_f05
    r = macro_f05(decode_f05(pairs, True), truth, ids, by="country")
    res = {"f05dec": r["f05"], "f05dec_sing": r["f05_singletons"], "f05dec_matched": r["f05_matched"],
           "f05dec_by": {c: v for c, v, _ in r["by"].iter_rows()}}
    best = (-1, None)
    for excl in (True, False):
        for thr in list(np.arange(0.2, 0.96, 0.05)) + [0.97, 0.98, 0.99]:
            f = macro_f05(decode(pairs, thr, excl), truth, ids)["f05"]
            if f > best[0]:
                best = (f, (round(float(thr), 2), excl))
    rb = macro_f05(decode(pairs, *best[1]), truth, ids, by="country")
    res.update({"thr_best": best[0], "thr": best[1], "thr_sing": rb["f05_singletons"],
                "thr_by": {c: v for c, v, _ in rb["by"].iter_rows()}})
    y, p = pairs["y"].to_numpy().astype(np.float32), pairs["p"].to_numpy()
    hard = pairs["n_tset"].to_numpy() >= 93
    res.update({"pair_logloss": logloss(y, p), "hard_n": int(hard.sum()), "hard_logloss": logloss(y[hard], p[hard]),
                "hard_auc": auc(y[hard], p[hard])})
    if bucket is not None:
        bi = ids.join(bucket, on="s1", how="semi")
        rr = macro_f05(decode_f05(pairs.filter(pl.col("s1").is_in(bi["s1"].implode())), True), truth, bi)
        res.update({"margin05_n": bi.height, "margin05_f05dec": rr["f05"]})
    log(tag, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if not isinstance(v, dict)},
        "by", {k: round(v, 5) for k, v in res["f05dec_by"].items()})
    return res


# ---------------------------------------------------------------------------------------------- main steps
def run_train_side(s1n, s23n, B, C, edges, P, D, ids):
    """Features for the shard pairs, then CV / OOV / LOCO / hard / density experiments."""
    import edit as E
    n23 = s23n.height
    P = P.with_columns(pl.col("qi").cast(pl.Int64), pl.col("ci").cast(pl.Int64).alias("cr"))
    if D is not None:
        D = D.with_columns(pl.col("qi").cast(pl.Int64), pl.when(pl.col("ci") >= n23).then(pl.col("ci") - n23).otherwise(pl.col("ci"))
                           .cast(pl.Int64).alias("cr"))
    U = pl.concat([P.select("qi", "cr"), *( [D.select("qi", "cr")] if D is not None else [])]).unique().sort("qi", "cr")
    U = U.with_columns(pl.col("qi").cast(pl.Int64))
    log("unique (qi, cr) to featurise", U.height)

    # word-identity independence on a 200k sample, full candidate pool
    samp = U.sample(min(200_000, U.height), seed=0)
    t = time.time()
    chk = E.cipher_check(gather_pairs(samp["qi"].to_numpy(), samp["cr"].to_numpy(), s1n, s23n),
                         s23n.select("country", "name_core"), jobs=4)
    M["cipher_check"] = {"pairs": samp.height, "letters_violations": chk["letters"]["violations"],
                         "digits_violations": chk["digits"]["violations"],
                         "digits_changed_numeric_only": {k: v for k, v in chk["digits"]["max_abs_diff"].items() if v > 0}}
    log("CIPHER CHECK PASSED on", samp.height, "pairs", f"{time.time() - t:.0f}s", M["cipher_check"])
    save_metrics()

    FE = edit_block(U, s1n, s23n, s23n.select("country", "name_core"), "train")
    FE.write_parquet(f"{OUT}/edit_train_pairs.parquet")

    # dec decoy features with three odds tables: all countries (CV), and each source country (LOCO)
    ctry = s1n["country"].to_numpy()
    countries = sorted(set(P["country"].unique().to_list()))
    ids1, ids23 = s1n["entity_id"], s23n["entity_id"]
    DEC = {}
    for tag, mask in [("all", C)] + [(c, C & (ctry == c)) for c in countries]:
        odds = fit_odds(mask, ids1, ids23, s1n["name_core"], s23n["name_core"], edges, f"odds[{tag}]")
        DEC[tag] = pl.concat([U, dec_block(U, odds, s1n, s23n, f"dec[{tag}]")], how="horizontal")
        save_metrics()

    base_cols = [c for c in P.columns if c not in NON_FEATURES]
    assert "y" not in base_cols and not (set(base_cols) & NON_FEATURES)
    log("shard feature columns", len(base_cols))

    def matrix(S, dec_tag):
        """Rows of S (shard frame) joined with dec[dec_tag] and edit features -> (X, cols) for all arms."""
        n0 = S.height
        J = S.join(DEC[dec_tag], on=["qi", "cr"], how="left").join(FE, on=["qi", "cr"], how="left")
        assert J.height == n0, "join changed the row count"
        miss = J["n_exact"].is_null().sum() + J["dec_n_extra"].is_null().sum()
        assert miss == 0, f"{miss} rows without features"
        cols = base_cols + DEC_COLS + E.FEATURES
        return J.select(cols).to_numpy().astype(np.float32), cols

    y = P["y"].to_numpy().astype(np.float32)
    hard = P["hard"].to_numpy()
    s1 = P["s1"]
    fold = (s1.hash(31) % 3).to_numpy()              # GroupKFold(3) by S1 (hash groups)
    es = ((s1.hash(29) % 10) == 0).to_numpy()        # inner early-stopping S1 (10%)
    pc = P.select("s1", "m", "y", "n_tset", "country")
    bucket = P.group_by("s1").agg(pl.col("p1_margin_c").abs().min().alias("mm")).filter(pl.col("mm") < 0.05).select("s1")
    truth = edges.filter(pl.col("s1").is_in(ids["s1"].implode()))
    log("truth edges for B", truth.height, "margin<0.05 S1", bucket.height)

    X, cols = matrix(P, "all")
    arms = {"BASE": [cols.index(c) for c in base_cols + DEC_COLS], "EDIT": list(range(len(cols)))}
    lex = [cols.index(c) for c in LEX_COLS]
    log("X", X.shape, f"{X.nbytes / 1e9:.1f}GB")
    M["n_features"] = {k: len(v) for k, v in arms.items()}

    # ---- CV (+ OOV + density) ----
    oof = {a: np.zeros(len(y), np.float32) for a in arms}
    oof_oov = {a: np.zeros(len(y), np.float32) for a in arms}
    models = {}
    gains = None
    for k in range(3):
        tr_all = np.where((fold != k) & ~es)[0]
        es_rows = np.where((fold != k) & es)[0]
        ev = np.where(fold == k)[0]
        tr, w = sample_train(tr_all, hard, seed=1 + k)
        for a, ci in arms.items():
            Xa = X[:, ci]
            bst, it = fit(Xa, y, tr, w, es_rows, [cols[i] for i in ci], f"CV fold{k} {a}")
            oof[a][ev] = predict(bst, it, Xa[ev])
            Xo = X[ev][:, ci].copy()
            for j in lex:
                Xo[:, ci.index(j)] = 0.0
            oof_oov[a][ev] = predict(bst, it, Xo)
            models[(k, a)] = (bst, it, ci)
            if k == 0 and a == "EDIT":
                g = bst.get_score(importance_type="total_gain")
                tot = sum(g.values())
                gains = sorted(((c, v / tot) for c, v in g.items()), key=lambda x: -x[1])
            del Xa, Xo
            gc.collect()
    pl.DataFrame({"feature": [g[0] for g in gains], "gain_share": [g[1] for g in gains]}).with_columns(
        pl.col("feature").is_in(E.FEATURES).alias("is_edit")).write_csv(f"{OUT}/feature_gain.csv")
    M["edit_gain_share_total"] = sum(v for c, v in gains if c in E.FEATURES)
    M["top_edit_features"] = [(c, round(v, 4), r + 1) for r, (c, v) in enumerate(gains) if c in E.FEATURES][:12]
    log("EDIT gain share", round(M["edit_gain_share_total"], 4), "top edit features (name, share, rank)", M["top_edit_features"])
    M["cv"] = {}
    for a in arms:
        M["cv"][a] = evaluate(pc.with_columns(pl.Series("p", oof[a])), ids, truth, f"CV {a}", bucket)
        M["cv"][a + "_OOV"] = evaluate(pc.with_columns(pl.Series("p", oof_oov[a])), ids, truth, f"CV {a} OOV")
        save_metrics()
    pl.DataFrame({"s1": P["s1"], "m": P["m"], "y": y, "p_base": oof["BASE"], "p_edit": oof["EDIT"],
                  "p_base_oov": oof_oov["BASE"], "p_edit_oov": oof_oov["EDIT"]}).write_parquet(f"{OUT}/oof.parquet")

    if D is not None:   # test-like decoy density: score the duplicated B rows with the out-of-fold models
        try:
            XD, cd = matrix(D, "all")
            assert cd == cols
            fd = (D["s1"].hash(31) % 3).to_numpy()
            M["density"] = {}
            for a in arms:
                pd_ = np.zeros(D.height, np.float32)
                for k in range(3):
                    bst, it, ci = models[(k, a)]
                    r = np.where(fd == k)[0]
                    pd_[r] = predict(bst, it, XD[r][:, ci])
                M["density"][a] = evaluate(D.select("s1", "m", "y", "n_tset", "country").with_columns(pl.Series("p", pd_)),
                                           ids, truth, f"DENSITY {a}")
            del XD
        except Exception as ex:
            log("density eval failed", repr(ex))
            M["density_error"] = repr(ex)
        save_metrics()
    del models
    gc.collect()

    # ---- LOCO ----
    M["loco"] = {}
    ctry_p = P["country"].to_numpy()
    for src in countries:
        for tgt in [c for c in countries if c != src]:
            Xl, cl = matrix(P, src)              # dec odds fitted on the SOURCE country only
            tr_all = np.where((ctry_p == src) & ~es)[0]
            es_rows = np.where((ctry_p == src) & es)[0]
            ev = np.where(ctry_p == tgt)[0]
            tr, w = sample_train(tr_all, hard, seed=7)
            ids_t = ids.filter(pl.col("country") == tgt)
            for var, drop in (("a", []), ("b", P1_COLS)):
                for a in arms:
                    ci = [i for i in arms[a] if cl[i] not in drop]
                    Xa = Xl[:, ci]
                    bst, it = fit(Xa, y, tr, w, es_rows, [cl[i] for i in ci], f"LOCO {src}->{tgt} ({var}) {a}")
                    p = predict(bst, it, Xa[ev])
                    M["loco"][f"{src}->{tgt}|{var}|{a}"] = evaluate(
                        pc[ev].with_columns(pl.Series("p", p)), ids_t, truth, f"LOCO {src}->{tgt} ({var}) {a}")
                    if var == "b" and a == "EDIT" and src == countries[-1]:
                        g = bst.get_score(importance_type="total_gain")
                        tot = sum(g.values())
                        M["loco_b_top_edit"] = sorted([(c, round(v / tot, 4)) for c, v in g.items() if c in E.FEATURES],
                                                      key=lambda x: -x[1])[:12]
                    del Xa, bst
                    gc.collect()
                    save_metrics()
            del Xl
            gc.collect()

    # training-side feature summary for the distribution table (y-rate by pattern)
    return P.select("s1", "m", "qi", "cr", "y", "country").join(FE, on=["qi", "cr"], how="left").with_columns(
        pl.Series("p_oof_base", oof["BASE"]))


def gate():
    """The approved STEP 1 gate (all three numbers are reported whatever the outcome)."""
    cv = M["cv"]
    fb, fe = cv["BASE"]["f05dec"], cv["EDIT"]["f05dec"]
    fbo, feo = cv["BASE_OOV"]["f05dec"], cv["EDIT_OOV"]["f05dec"]
    lost = fb - fbo
    rec = (feo - fbo) / lost if lost > 0 else float("nan")
    cv_ok = fe >= fb
    oov_pass = bool(cv_ok and lost > 0 and rec >= 0.30)
    L = M["loco"]
    dirs = sorted({k.split("|")[0] for k in L})
    db = {d: L[f"{d}|b|EDIT"]["f05dec"] - L[f"{d}|b|BASE"]["f05dec"] for d in dirs}
    da = {d: L[f"{d}|a|EDIT"]["f05dec"] - L[f"{d}|a|BASE"]["f05dec"] for d in dirs}
    loco_pass = bool(all(v > 0 for v in db.values()) and all(v >= 0 for v in da.values()))
    hb, he = cv["BASE"]["hard_logloss"], cv["EDIT"]["hard_logloss"]
    hard_drop = (hb - he) / hb
    hard_pass = bool(hard_drop >= 0.03 and cv_ok)
    M["gate"] = {"cv_delta_f05dec": fe - fb, "cv_not_worse": bool(cv_ok),
                 "oov": {"base": fb, "base_oov": fbo, "edit": fe, "edit_oov": feo, "lost": lost,
                         "recovered_frac": rec, "alt_loss_ratio": 1 - (fe - feo) / lost if lost > 0 else None,
                         "pass": oov_pass},
                 "loco": {"delta_b": db, "delta_a": da, "pass": loco_pass},
                 "hard": {"base_ll": hb, "edit_ll": he, "rel_drop": hard_drop, "pass": hard_pass},
                 "PASS": bool(oov_pass or loco_pass or hard_pass)}
    log("GATE", M["gate"])
    save_metrics()


def run_test_side(train_feats):
    """Edit features on the dec test pairs: per-country distributions, pattern tables, France examples."""
    import edit as E
    cols = ["entity_id", "country", "business_name", "business_address", "name_core", "addr_clean", "addr_words", "addr_nums"]
    t1 = pl.read_parquet(find("ber-block-test/**/test_s1n.parquet"), columns=cols)
    t23 = pl.read_parquet(find("ber-block-test/**/test_s23n.parquet"), columns=cols)
    ts = pl.read_parquet(find("ber-dec-test/**/test_scores.parquet"))
    log("test s1n", t1.shape, "s23n", t23.shape, "dec test_scores", ts.shape)
    n0 = ts.height
    ts = (ts.join(t1.select(pl.col("entity_id").alias("s1"), pl.int_range(pl.len()).alias("qi"), "country"), on="s1")
            .join(t23.select(pl.col("entity_id").alias("m"), pl.int_range(pl.len()).alias("cr")), on="m"))
    log("dec test pairs joined to records", n0, "->", ts.height)
    assert ts.height == n0, "test pairs lost in the id join"
    assert ts.select("s1", "m").is_duplicated().sum() == 0
    U = ts.select(pl.col("qi").cast(pl.Int64), pl.col("cr").cast(pl.Int64))
    FT = edit_block(U, t1, t23, t23.select("country", "name_core"), "test", keep_tokens=True)
    T = pl.concat([ts, FT.drop("qi", "cr")], how="horizontal")
    T.drop("add_toks", "drop_toks").write_parquet(f"{OUT}/edit_test_pairs.parquet")
    band = (pl.when(pl.col("p") >= 0.998).then(pl.lit("conf>=.998"))
            .when(pl.col("p") >= 0.9).then(pl.lit(".9-.998"))
            .when(pl.col("p") >= 0.3).then(pl.lit("mid.3-.9"))
            .when(pl.col("p") >= 0.02).then(pl.lit(".02-.3")).otherwise(pl.lit("<.02")))
    T = T.with_columns(band.alias("band"))

    # distributions: train B (by country) vs test (by country), mean and share > 0
    tr = train_feats.with_columns(("train_" + pl.col("country")).alias("grp"))
    te = T.with_columns(("test_" + pl.col("country")).alias("grp"))
    rows = []
    for c in E.FEATURES:
        for name, fr in (("train", tr), ("test", te)):
            g = fr.group_by("grp").agg(pl.col(c).fill_nan(None).mean().alias("mean"),
                                       (pl.col(c).fill_nan(0) > 0).mean().alias("share_pos"),
                                       pl.col(c).is_nan().mean().alias("nan"))
            rows += [{"feature": c, **r} for r in g.to_dicts()]
    pl.DataFrame(rows).sort("feature", "grp").write_csv(f"{OUT}/dist_by_country.csv")

    # pattern table: training match rate vs test dec p, per country
    pats = {"n_sub_semantic>=1": pl.col("n_sub_semantic") >= 1, "only_one_semantic_sub": pl.col("only_diff_is_one_semantic_sub") == 1,
            "only_one_add": pl.col("only_diff_is_one_add") == 1, "only_typos": pl.col("only_diff_is_typos") == 1,
            "add_in_s1_addr>0": pl.col("add_in_s1_addr") > 0, "cat_swap_same_addr": pl.col("cat_swap_same_addr") == 1,
            "hn_same_street_diff": pl.col("hn_same_street_diff") == 1,
            "same_name_diff_street_same_hn": pl.col("same_name_diff_street_same_hn") == 1,
            "add_is_numeric": pl.col("add_is_numeric") == 1, "no_name_diff": (pl.col("n_add") + pl.col("n_drop") + pl.col("n_sub_typo") + pl.col("n_sub_weak") + pl.col("n_sub_abbrev")) == 0}
    prow = []
    for nm, e in pats.items():
        a = tr.filter(e).group_by("country").agg(pl.len().alias("n"), pl.col("y").mean().alias("train_match_rate"),
                                                 pl.col("p_oof_base").mean().alias("train_oof_p"))
        b = T.filter(e).group_by("country").agg(pl.len().alias("n"), pl.col("p").mean().alias("test_dec_p"),
                                                ((pl.col("p") >= 0.02) & (pl.col("p") < 0.998)).mean().alias("test_band_share"),
                                                (pl.col("p") >= 0.9).mean().alias("test_p>=.9"))
        pairs_per_s1 = T.group_by("country").agg(pl.col("s1").n_unique().alias("S"))
        b = b.join(pairs_per_s1, on="country").with_columns((pl.col("n") / pl.col("S")).alias("per_s1")).drop("S")
        prow += [{"pattern": nm, "split": "train", **r} for r in a.to_dicts()]
        prow += [{"pattern": nm, "split": "test", **r} for r in b.to_dicts()]
    PT = pl.DataFrame(prow)
    PT.write_csv(f"{OUT}/pattern_rates.csv")

    # band counts per S1 (dec) for reference
    bc = T.group_by("country", "band").agg(pl.len().alias("pairs")).join(
        T.group_by("country").agg(pl.col("s1").n_unique().alias("S")), on="country").with_columns(
        (pl.col("pairs") / pl.col("S")).alias("per_s1")).sort("country", "band")
    M["test_band_per_s1"] = bc.to_dicts()

    # France examples: highest n_sub_semantic (tie: closest to p=0.5), and one-swap pairs in the band
    FR = T.filter(~pl.col("country").is_in(list(set(train_feats["country"].unique().to_list()))))
    M["unlabelled_countries"] = FR["country"].unique().to_list()
    show = ["s1", "m", "p", "band", "a_raw", "b_raw", "a_addr_raw", "b_addr_raw", "n_sub_semantic", "add_toks", "drop_toks",
            "n_exact", "n_sub_typo", "n_add", "n_drop", "add_in_s1_addr", "addr_near_identical", "cat_swap_same_addr",
            "hn_same_street_diff", "hn_delta_signed"]

    def with_raw(fr):
        """Attach raw names / addresses for display."""
        return (fr.join(t1.select(pl.col("entity_id").alias("s1"), pl.col("business_name").alias("a_raw"),
                                  pl.col("business_address").alias("a_addr_raw")), on="s1")
                  .join(t23.select(pl.col("entity_id").alias("m"), pl.col("business_name").alias("b_raw"),
                                   pl.col("business_address").alias("b_addr_raw")), on="m"))
    top = with_raw(FR.with_columns((pl.col("p") - 0.5).abs().alias("_d")).sort(["n_sub_semantic", "_d"], descending=[True, False]).head(30))
    top.select(show).write_csv(f"{OUT}/france_top30.csv")
    sw = with_raw(FR.filter((pl.col("only_diff_is_one_semantic_sub") == 1) & (pl.col("p") >= 0.02) & (pl.col("p") < 0.998))
                  .sample(n=30, seed=0, with_replacement=False) if FR.filter((pl.col("only_diff_is_one_semantic_sub") == 1) & (pl.col("p") >= 0.02) & (pl.col("p") < 0.998)).height >= 30 else FR.head(0))
    sw.select(show).write_csv(f"{OUT}/france_swap30_band.csv")

    # report-only string counters for the patterns in his log (never features)
    def has_tok(col, w):
        return pl.col(col).str.contains(rf"(^| ){w}( |$)")
    ctr = {}
    for nm, e in {"added 'france'": has_tok("add_toks", "france"), "added 'ei'": has_tok("add_toks", "ei"),
                  "added token in S1 address (city-like)": pl.col("add_in_s1_addr") > 0,
                  "one semantic swap, same address": pl.col("cat_swap_same_addr") == 1}.items():
        g = FR.filter(e)
        ctr[nm] = {"pairs": g.height, "p>=.998": g.filter(pl.col("p") >= 0.998).height,
                   "p<.02": g.filter(pl.col("p") < 0.02).height,
                   "band": g.filter((pl.col("p") >= 0.02) & (pl.col("p") < 0.998)).height, "mean_p": g["p"].mean()}
    M["france_pattern_counts"] = ctr
    log("France pattern counts", ctr)
    save_metrics()
    return PT, top, sw, bc


def report(PT, top, sw, bc):
    """edit_quick_report.md: gate, CV / OOV / LOCO / hard / density tables, feature gains, France checks."""
    L = []
    g = M["gate"]
    L += ["# edit-quick (STEP 1) report", "",
          f"**GATE: {'PASS' if g['PASS'] else 'FAIL'}**  (OOV {g['oov']['pass']}, LOCO {g['loco']['pass']}, hard {g['hard']['pass']})", "",
          "## Gate numbers",
          f"- CV f05 (his F05 decoder, excl): BASE {g['oov']['base']:.5f} -> EDIT {g['oov']['edit']:.5f} (delta {g['cv_delta_f05dec']:+.5f})",
          f"- OOV (word-odds features zeroed at evaluation): BASE {g['oov']['base_oov']:.5f}, EDIT {g['oov']['edit_oov']:.5f}; "
          f"lost {g['oov']['lost']:.5f}; recovered fraction {g['oov']['recovered_frac']:.3f} (alt: 1 - EDIT loss / BASE loss = {g['oov']['alt_loss_ratio']})",
          f"- LOCO (b, no p1) deltas: {', '.join(f'{k} {v:+.5f}' for k, v in g['loco']['delta_b'].items())}; "
          f"(a) deltas: {', '.join(f'{k} {v:+.5f}' for k, v in g['loco']['delta_a'].items())}",
          f"- Hard pairs (n_tset>=93) logloss: BASE {g['hard']['base_ll']:.5f} -> EDIT {g['hard']['edit_ll']:.5f} (rel drop {g['hard']['rel_drop']:+.2%})", ""]
    L += ["## All evaluations", "", "| eval | f05dec | US | India | singletons | best thr f05 (thr, excl) | hard logloss | hard AUC | margin<.05 f05 |",
          "|---|---|---|---|---|---|---|---|---|"]
    evs = [(f"CV {k}", v) for k, v in M["cv"].items()] + [(f"DENSITY {k}", v) for k, v in M.get("density", {}).items()] + \
          [(f"LOCO {k}", v) for k, v in M["loco"].items()]
    for nm, r in evs:
        by = r["f05dec_by"]
        L.append(f"| {nm} | {r['f05dec']:.5f} | {by.get('US', float('nan')):.5f} | {by.get('India', float('nan')):.5f} | "
                 f"{r['f05dec_sing']:.5f} | {r['thr_best']:.5f} {r['thr']} | {r['hard_logloss']:.5f} | {r['hard_auc']:.5f} | "
                 f"{r.get('margin05_f05dec', float('nan')):.5f} |")
    L += ["", f"Edit features' share of total gain (CV fold 0, EDIT): {M['edit_gain_share_total']:.4f}",
          f"Top edit features (name, share, rank among all): {M['top_edit_features']}",
          f"LOCO (b) top edit features: {M.get('loco_b_top_edit')}", "",
          f"Cipher check: {M['cipher_check']}", "", "## Patterns: training match rate vs test dec p", "",
          "| pattern | split | country | n | per S1 | train match rate | train OOF p (BASE) | test dec p | test band share | test p>=.9 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in PT.sort("pattern", "split", "country").to_dicts():
        f = lambda k: "" if r.get(k) is None else f"{r[k]:.3f}"
        L.append(f"| {r['pattern']} | {r['split']} | {r['country']} | {r['n']} | {f('per_s1')} | {f('train_match_rate')} | "
                 f"{f('train_oof_p')} | {f('test_dec_p')} | {f('test_band_share')} | {f('test_p>=.9')} |")
    L += ["", "## France pattern counts (report-only string checks, never features)", "", "```", json.dumps(M["france_pattern_counts"], indent=1), "```",
          "", "## Dec test bands per S1", "", "```", str(bc), "```", "",
          "## 30 France pairs with the highest n_sub_semantic (tie: p closest to 0.5)", ""]

    def table(fr):
        """Markdown rows for the example frames."""
        out = ["| p | S1 name | candidate name | S1 address | candidate address | sem | added | dropped | same addr |", "|---|---|---|---|---|---|---|---|---|"]
        for r in fr.to_dicts():
            cl = lambda s: str(s).replace("|", "/")[:60]
            out.append(f"| {r['p']:.3f} | {cl(r['a_raw'])} | {cl(r['b_raw'])} | {cl(r['a_addr_raw'])} | {cl(r['b_addr_raw'])} | "
                       f"{int(r['n_sub_semantic'])} | {cl(r['add_toks'])} | {cl(r['drop_toks'])} | {int(r['addr_near_identical'])} |")
        return out
    L += table(top)
    L += ["", "## 30 random France band pairs (.02-.998) whose ONLY difference is one semantic swap", ""] + table(sw)
    open(f"{OUT}/edit_quick_report.md", "w").write("\n".join(L) + "\n")
    log("report written")


def main():
    """All steps; metrics.json + progress.log always written (Kaggle keeps no output from failed runs)."""
    try:
        s1n, s23n, B, C, edges, P, D, ids = load_train()
        train_feats = run_train_side(s1n, s23n, B, C, edges, P, D, ids)
        del s1n, s23n, P, D
        gc.collect()
        gate()
        PT, top, sw, bc = run_test_side(train_feats)
        report(PT, top, sw, bc)
        M["status"] = "done"
    except Exception as ex:
        import traceback
        M["status"] = "error"
        M["error"] = repr(ex)
        log("ERROR", repr(ex))
        log(traceback.format_exc())
    finally:
        save_metrics()
        log("FINISHED status", M["status"])


if __name__ == "__main__":
    main()
