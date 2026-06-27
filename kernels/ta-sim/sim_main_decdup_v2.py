"""ta-sim: label-safe leave-one-country-out simulation of EM prior shift and pseudo-label self-training.

Inputs (kernel_sources): kavyachetwani/ta-regen-train -> work/s2feat_train/*.parquet (stage-2 features of Jivansh's
ber-decdup recipe for the B slice, pre-negative-sampling, decoy-duplicated = test-like density), work/cfg.json.
Decoders, exclusivity, prior thresholds and the metric are imported from his src/ber (embedded below), not re-implemented.

Directions: SRC=US -> TGT=India and SRC=India -> TGT=US. SRC trains (non-val rows) with early stopping + decoder tuning on
SRC validation rows (his hash(13) rule); TGT is every B S1 of the other country. Country is used only to split/group.
Caveat: stage-1 context features (p1_*) and decoy word odds were fitted on slices containing BOTH countries.
"""
import base64, glob, io, json, os, shutil, sys, tarfile, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
OUT = {"configs": [], "em": [], "pl": [], "notes": []}
REPORT = []
NEG_RATE = 0.2            # his --neg_rate for ber-decdup
HI_GRID = [0.98, 0.995]
W_GRID = [0.5, 1.0]
MAX_SRC_S1 = int(os.environ.get("TA_MAX_SRC_S1", "0"))    # 0 = no subsample
T0 = time.time()

# copied verbatim from his scripts/run.py (XGB_PARAMS); run.py is a CLI script and cannot be imported
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                  device="cuda" if shutil.which("nvidia-smi") else "cpu",
                  eta=0.08, max_depth=0, grow_policy="lossguide", max_leaves=255, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, max_bin=256)
ROUNDS = 1500


def log(*a):
    """Timestamped print."""
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def setup_code():
    """Extract his src/ber from the embedded tarball, install his deps (same as his wrapper), import-check."""
    import subprocess
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(W)
    subprocess.run("pip install -q sparse_dot_topn indic_transliteration rapidfuzz polars lightgbm", shell=True)
    sys.path.insert(0, f"{W}/code/src")
    import ber.pipeline, ber.metric, ber.io      # fail fast if anything is missing


def find_one(pattern):
    """Return the unique path under /kaggle/input matching a recursive glob."""
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"missing input {pattern}"
    return hits[0]


def load_inputs():
    """Load stage-2 features, feature columns, B-slice S1 ids with country, and ground-truth edges."""
    from ber.io import find_dataset_dir, read_source, read_ground_truth
    feat_dir = os.path.dirname(find_one("s2feat_train/part_000.parquet"))
    cfg = json.load(open(os.path.join(os.path.dirname(feat_dir), "cfg.json")))
    cols = cfg["cols"]
    df = pl.read_parquet(f"{feat_dir}/*.parquet")
    log("s2feat", df.shape, "cols", len(cols))
    dd = find_dataset_dir(os.path.dirname(os.path.dirname(find_one("dataset/train/train_source1.tsv"))))
    s1 = read_source(f"{dd}/train/train_source1.tsv").select(pl.col("entity_id").alias("s1"), "country")
    h = s1.select((pl.col("s1").hash(11) % 1000).alias("h"))["h"].to_numpy()
    B = s1.filter(pl.Series((h >= 350) & (h < 700)))          # his B slice for frac_a = frac_b = 0.35
    seen = df.select("s1").unique()
    cover = seen.join(B, on="s1", how="semi").height / seen.height
    log("B slice from hash:", B.height, "S1; s2feat S1 inside it:", round(cover, 5))
    if cover < 0.999:     # polars hash differs from the regen kernel: fall back to the S1s that have candidates
        OUT["notes"].append(f"hash B-slice check failed (cover {cover:.4f}); TGT ids = S1 with >=1 stage-2 candidate")
        B = df.select("s1", "country").unique()
    else:
        OUT["notes"].append(f"TGT ids = all B-slice S1 of the country ({B.height} total), incl. S1 with no stage-2 candidate")
    edges = read_ground_truth(dd)
    return df, cols, B, edges


def sample_rows(df, hard_col, y_col, seed):
    """His easy-negative sampling: hard rows always kept (w=1), easy negatives kept w.p. NEG_RATE with w=1/NEG_RATE."""
    rng = np.random.default_rng(seed)
    hard = df[hard_col].to_numpy()
    keep = hard | (rng.random(df.height) < NEG_RATE)
    w = np.where(hard, 1.0, 1.0 / NEG_RATE).astype(np.float32)
    return df.filter(pl.Series(keep)), w[keep]


def fit(tr, wtr, va, cols, y_col="y"):
    """XGBoost with his params, early stopping on the SRC validation rows."""
    import xgboost as xgb
    dtr = xgb.DMatrix(tr.select(cols).to_numpy().astype(np.float32), label=tr[y_col].to_numpy(), weight=wtr,
                      feature_names=cols)
    dva = xgb.DMatrix(va.select(cols).to_numpy().astype(np.float32), label=va["y"].to_numpy(), feature_names=cols)
    t = time.time()
    bst = xgb.train(XGB_PARAMS, dtr, num_boost_round=ROUNDS, evals=[(dva, "val")], early_stopping_rounds=100,
                    verbose_eval=250)
    log("fit rows", tr.height, "best_iter", bst.best_iteration, f"{time.time() - t:.0f}s")
    return bst


def predict(bst, df, cols):
    """Probabilities up to the best iteration."""
    return bst.inplace_predict(df.select(cols).to_numpy().astype(np.float32),
                               iteration_range=(0, bst.best_iteration + 1))


def tune_global(va, ids, truth):
    """His tune_decoder grid (thresholds x exclusivity + expected-F0.5 decoder) on SRC validation; returns best choice."""
    from ber.pipeline import decode, decode_f05
    from ber.metric import macro_f05
    best = (-1, None)
    for excl in [False, True]:
        for thr in list(np.arange(0.2, 0.96, 0.05)) + [0.97, 0.98, 0.99]:
            f = macro_f05(decode(va, thr, excl), truth, ids)["f05"]
            if f > best[0]:
                best = (f, (float(thr), excl))
        f = macro_f05(decode_f05(va, excl), truth, ids)["f05"]
        if f > best[0]:
            best = (f, ("f05", excl))
    return best


def apply_global(pairs, choice):
    """Decode with a (thr|'f05', excl) choice from tune_global."""
    from ber.pipeline import decode, decode_f05
    thr, excl = choice
    return decode_f05(pairs, excl) if thr == "f05" else decode(pairs, thr, excl)


def em_prior(p, pi_s, max_iter=100, tol=1e-6):
    """Saerens-Latinne-Decaestecker EM: re-estimate the target positive rate pi_t and rescale posteriors.
    p are posteriors calibrated to prior pi_s. Returns (rescaled p, pi_t, iterations)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    pi_t = pi_s
    for it in range(1, max_iter + 1):
        a = (pi_t / pi_s) * p
        b = ((1 - pi_t) / (1 - pi_s)) * (1 - p)
        q = a / (a + b)
        new = float(q.mean())
        if abs(new - pi_t) < tol:
            pi_t = new
            break
        pi_t = new
    a = (pi_t / pi_s) * p
    b = ((1 - pi_t) / (1 - pi_s)) * (1 - p)
    return (a / (a + b)).astype(np.float32), pi_t, it


def pseudo_labels(tgt_unlabelled, p, hi):
    """S1-level confident pseudo-labels from MODEL PREDICTIONS ONLY. tgt_unlabelled must not carry y/hard.
    An S1 is confident if every candidate has p >= hi or p <= 1-hi; its pairs get y_pl = (p >= hi)."""
    assert "y" not in tgt_unlabelled.columns and "hard" not in tgt_unlabelled.columns, "label leak into pseudo-labelling"
    t = tgt_unlabelled.with_columns(pl.Series("_p", p))
    conf = t.group_by("s1").agg(((pl.col("_p") >= hi) | (pl.col("_p") <= 1 - hi)).all().alias("_c"))
    t = t.join(conf, on="s1").filter(pl.col("_c"))
    t = t.with_columns((pl.col("_p") >= hi).cast(pl.Float32).alias("y_pl"))
    # sampler's hard flag recomputed from the pseudo-label + his rank rule (never from ground truth)
    hard = (pl.col("y_pl") == 1) | (pl.col("sim_mix_rank_q") <= 5) | (pl.col("tok_score_rank_q") <= 5)
    if "dense_score_rank_q" in t.columns:
        hard = hard | (pl.col("dense_score_rank_q") <= 5)
    return t.with_columns(hard.alias("hard_pl")).drop("_p", "_c"), conf["_c"].sum()


def evaluate(name, direction, pred, truth, ids_b):
    """Macro F0.5 over ALL TGT S1 (his metric), per margin bucket, singleton accuracy, avg predicted matches per S1."""
    from ber.metric import macro_f05
    r = macro_f05(pred, truth, ids_b, by="bucket")
    by = {row["bucket"]: (round(row["f"], 5), row["len"]) for row in r["by"].iter_rows(named=True)}
    row = {"direction": direction, "config": name, "f05": round(r["f05"], 5),
           "f05_margin_lt05": by.get("<0.05", (None,))[0], "f05_margin_ge05": by.get(">=0.05", (None,))[0],
           "f05_nocand": by.get("nocand", (None,))[0], "singleton_acc": round(r["f05_singletons"], 5),
           "f05_matched": round(r["f05_matched"], 5), "avg_pred_per_s1": round(pred.height / ids_b.height, 4)}
    OUT["configs"].append(row)
    log("RESULT", row)
    return row


def margin_buckets(tgt, ids):
    """Fixed per-S1 ambiguity bucket: |p1_margin_c| of the S1's top stage-1 candidate (margin of this S1 over the
    best competing S1 for that record). Same for every config; S1 with no stage-2 candidate -> 'nocand'."""
    m = (tgt.sort("p1", descending=True).group_by("s1").agg(pl.col("p1_margin_c").first().abs().alias("mg")))
    b = ids.join(m, on="s1", how="left").with_columns(
        pl.when(pl.col("mg").is_null()).then(pl.lit("nocand"))
        .when(pl.col("mg") < 0.05).then(pl.lit("<0.05")).otherwise(pl.lit(">=0.05")).alias("bucket"))
    log("bucket sizes", b.group_by("bucket").len().to_dicts())
    return b.select("s1", "bucket")


def run_direction(df, cols, B, edges, src_c, tgt_c):
    """All configs for one SRC -> TGT direction. Returns TGT frames needed for PL*+EM."""
    from ber.pipeline import prior_thresholds, decode_by_country
    d = f"{src_c}->{tgt_c}"
    log("=====", d)
    src = df.filter(pl.col("country") == src_c)
    if MAX_SRC_S1:
        ss = src.select("s1").unique().sort("s1").filter((pl.col("s1").hash(7) % 1_000_000) <
                                                         MAX_SRC_S1 / src["s1"].n_unique() * 1_000_000)
        src = src.join(ss, on="s1", how="semi")
        OUT["notes"].append(f"{d}: SRC subsampled to {src['s1'].n_unique()} S1 (hash 7)")
    tr, va = src.filter(~pl.col("is_val")), src.filter(pl.col("is_val"))
    tgt = df.filter(pl.col("country") == tgt_c)
    ids = B.filter(pl.col("country") == tgt_c).select("s1")
    ids_b = margin_buckets(tgt, ids)
    truth = edges.join(ids, on="s1", how="semi")
    va_ids = B.filter(pl.col("country") == src_c).join(va.select("s1").unique(), on="s1", how="semi").select("s1")
    va_truth = edges.join(va_ids, on="s1", how="semi")
    tgt_nolab = tgt.drop("y", "hard")          # everything label-free flows from this frame
    info = {"direction": d, "src_train_s1": tr["s1"].n_unique(), "src_val_s1": va["s1"].n_unique(),
            "tgt_s1": ids.height, "tgt_pairs": tgt.height, "true_tgt_pair_rate": float(tgt["y"].mean())}

    # ---- BASE
    trs, w = sample_rows(tr, "hard", "y", seed=1)
    bst = fit(trs, w, va, cols)
    pva = predict(bst, va, cols)
    vfr = va.select("s1", "m", "y").with_columns(pl.Series("p", pva))
    pi_s = float(tr["y"].mean())                  # weighted sampling keeps the model calibrated to the unsampled rate
    info.update({"pi_s_src_train_rate": pi_s, "src_val_true_rate": float(va["y"].mean()),
                 "src_val_mean_p": float(pva.mean())})
    best = tune_global(vfr, va_ids, va_truth)
    info["base_choice"] = str(best[1]); info["src_val_f05"] = round(best[0], 5)
    p_base = predict(bst, tgt, cols)
    tp = tgt.select("s1", "m").with_columns(pl.Series("p", p_base))
    evaluate("BASE", d, apply_global(tp, best[1]), truth, ids_b)

    # ---- PRIOR (his prior_thresholds: SRC val bands vs TGT band density; TGT country treated as unlabelled)
    trc = B.filter(pl.col("country") == src_c).select("s1", "country")
    tec = B.filter(pl.col("country") == tgt_c).select("s1", "country")
    thr_c, _ = prior_thresholds(vfr, tp, trc, tec)
    info["prior_thr"] = thr_c
    evaluate("PRIOR", d, decode_by_country(tp, thr_c, tec), truth, ids_b)

    # ---- EM (no hand thresholds): rescaled probs -> his expected-F0.5 decoder with exclusivity
    from ber.pipeline import decode_f05
    p_em, pi_t, iters = em_prior(p_base, pi_s)
    OUT["em"].append({"direction": d, "config": "EM", "pi_s": pi_s, "pi_t": pi_t, "iters": iters,
                      "true_tgt_pair_rate": info["true_tgt_pair_rate"], "tgt_mean_p_base": float(p_base.mean())})
    log("EM pi_s", pi_s, "pi_t", pi_t, "iters", iters, "true", info["true_tgt_pair_rate"])
    evaluate("EM", d, decode_f05(tp.with_columns(pl.Series("p", p_em)), True), truth, ids_b)

    # ---- PL grid (one round), confidence from BASE probabilities
    pl_probs = {}
    for hi in HI_GRID:
        pseudo, n_conf = pseudo_labels(tgt_nolab, p_base, hi)
        acc_pairs = pseudo.join(tgt.select("s1", "m", "y"), on=["s1", "m"])      # diagnostics only, after labelling
        pl_info = {"direction": d, "hi": hi, "confident_s1_frac": round(int(n_conf) / ids.height, 4),
                   "pseudo_pairs": pseudo.height, "pseudo_pos": int(pseudo["y_pl"].sum()),
                   "pseudo_label_acc": round(float((acc_pairs["y_pl"] == acc_pairs["y"]).mean()), 5)
                   if acc_pairs.height else None}
        OUT["pl"].append(pl_info); log("PL", pl_info)
        ps, pw = sample_rows(pseudo, "hard_pl", "y_pl", seed=2)
        for wgt in W_GRID:
            name = f"PL-hi{hi}-w{wgt}"
            both = pl.concat([trs.select(*cols, pl.col("y").cast(pl.Float32).alias("yy")),
                              ps.select(*cols, pl.col("y_pl").alias("yy"))])
            wts = np.concatenate([w, pw * wgt]).astype(np.float32)
            b2 = fit(both, wts, va, cols, y_col="yy")
            p_pl = predict(b2, tgt, cols)
            pv2 = va.select("s1", "m", "y").with_columns(pl.Series("p", predict(b2, va, cols)))
            best2 = tune_global(pv2, va_ids, va_truth)
            evaluate(name, d, apply_global(tp.with_columns(pl.Series("p", p_pl)), best2[1]), truth, ids_b)
            pl_probs[name] = (p_pl, float(both["yy"].to_numpy() @ wts / wts.sum()))
            del both, b2
    OUT.setdefault("info", []).append(info)
    return {"tp": tp, "truth": truth, "ids_b": ids_b, "pi_s": pi_s, "pl_probs": pl_probs, "d": d}


def write_report():
    """sim_report.md + metrics.json from everything collected so far (called even after a crash)."""
    res = pl.DataFrame(OUT["configs"]) if OUT["configs"] else None
    L = ["# ta-sim: EM prior shift + pseudo-label self-training (LOCO on ber-decdup stage-2 features)\n",
         f"Runtime {time.time() - T0:.0f}s. Source features: kavyachetwani/ta-regen-train (his ber-decdup recipe, "
         "regenerated). Stage-1 context and decoy word odds were fitted on slices containing BOTH countries.\n",
         "Margin bucket = |p1_margin_c| of the S1's top stage-1 candidate (fixed across configs).\n"]
    L += [f"- {n}" for n in OUT["notes"]]
    if res is not None:
        with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=250, fmt_str_lengths=40):
            L += ["\n## F0.5 on ALL TGT S1\n```", str(res), "```"]
            base = res.filter(pl.col("config") == "PRIOR").select("direction", pl.col("f05").alias("prior"))
            dl = res.join(base, on="direction").with_columns((pl.col("f05") - pl.col("prior")).round(5).alias("d_vs_prior"))
            piv = dl.pivot(on="direction", index="config", values="d_vs_prior")
            L += ["\n## Delta vs PRIOR (gate: >= +0.001 in BOTH directions)\n```", str(piv), "```"]
    for k in ["info", "em", "pl"]:
        if OUT.get(k):
            L += [f"\n## {k}\n```", json.dumps(OUT[k], indent=1, default=str), "```"]
    open(f"{W}/sim_report.md", "w").write("\n".join(L))
    json.dump(OUT, open(f"{W}/metrics.json", "w"), indent=1, default=str)
    if res is not None:
        res.write_csv(f"{W}/sim_results.csv")


def main():
    """Both directions, then PL*+EM for the PL config with the best mean F0.5 over the two directions."""
    setup_code()
    df, cols, B, edges = load_inputs()
    keep = {}
    for src_c, tgt_c in [("US", "India"), ("India", "US")]:
        keep[(src_c, tgt_c)] = run_direction(df, cols, B, edges, src_c, tgt_c)
        write_report()
    from ber.pipeline import decode_f05
    res = pl.DataFrame(OUT["configs"]).filter(pl.col("config").str.starts_with("PL-"))
    star = res.group_by("config").agg(pl.col("f05").mean()).sort("f05", descending=True)["config"][0]
    OUT["notes"].append(f"PL* = {star} (best mean F0.5 over both directions)")
    for k in keep.values():
        p_pl, pi_s_pl = k["pl_probs"][star]
        p_em, pi_t, iters = em_prior(p_pl, pi_s_pl)
        OUT["em"].append({"direction": k["d"], "config": "PL*+EM", "pi_s": pi_s_pl, "pi_t": pi_t, "iters": iters})
        evaluate("PL*+EM", k["d"], decode_f05(k["tp"].with_columns(pl.Series("p", p_em)), True), k["truth"], k["ids_b"])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["notes"].append("CRASH: " + traceback.format_exc()[-1500:])
        traceback.print_exc()
    finally:
        write_report()
        shutil.rmtree(f"{W}/code", ignore_errors=True)
        print("DONE", flush=True)
