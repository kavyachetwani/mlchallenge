"""ta-sim (ber-big): label-safe leave-one-country-out simulation of EM prior shift and pseudo-label self-training
under a DECOY-DENSITY shift.

Inputs (kernel_sources): kavyachetwani/ta-regen-train (ber-big flags) -> work/s2feat_train (B-slice stage-2 features,
normal density, pre-negative-sampling), work/s2dup_train (same B slice rebuilt with decoy duplication, dup_near 5,
re-scored by the trained stage-1 model = test-like density), work/cfg.json.
SRC = one country's NORMAL rows (his recipe: train on non-val, early stop + decoder tuning on val);
TGT = the other country's DUPLICATED rows (test-like), every non-dropped B S1 of that country.
Decoders, exclusivity, prior thresholds and the metric are imported from his src/ber (embedded), not re-implemented.
Caveat: stage-1 context (p1_*) was fitted on slice A containing BOTH countries.
"""
import base64, glob, io, json, os, shutil, sys, tarfile, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
OUT = {"configs": [], "em": [], "pl": [], "notes": [], "shift": []}
NEG_RATE = 0.25           # his --neg_rate for ber-big
HI_GRID = [0.98, 0.995]
W_GRID = [0.5, 1.0]
FIXED_THR = {"US": 0.90, "India": 0.85, "France": 0.97}   # the literal 0.9757 thresholds (EXPERIMENTS LB row)
MAX_SRC_S1 = int(os.environ.get("TA_MAX_SRC_S1", "0"))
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
    """Normal + duplicated stage-2 features, feature columns, B-slice (non-dropped) S1 ids with country, GT edges."""
    from ber.io import find_dataset_dir, read_source, read_ground_truth
    norm_dir = os.path.dirname(find_one("s2feat_train/part_000_*.parquet"))
    dup_dir = os.path.dirname(find_one("s2dup_train/part_000_*.parquet"))
    cfg = json.load(open(os.path.join(os.path.dirname(norm_dir), "cfg.json")))
    cols = cfg["cols"]
    df = pl.read_parquet(f"{norm_dir}/*.parquet")
    dup = pl.read_parquet(f"{dup_dir}/*.parquet")
    log("s2feat", df.shape, "s2dup", dup.shape, "cols", len(cols))
    dd = find_dataset_dir(os.path.dirname(os.path.dirname(find_one("dataset/train/train_source1.tsv"))))
    s1 = read_source(f"{dd}/train/train_source1.tsv").select(pl.col("entity_id").alias("s1"), "country")
    h = s1.select((pl.col("s1").hash(11) % 1000).alias("h"))["h"].to_numpy()
    dr = s1.select((pl.col("s1").hash(17) % 1000).alias("d"))["d"].to_numpy() < 190
    B = s1.filter(pl.Series((h >= 450) & (h < 900) & ~dr))      # his B slice (frac 0.45+0.45), dropped S1 excluded
    seen = pl.concat([df.select("s1"), dup.select("s1")]).unique()
    cover = seen.join(B, on="s1", how="semi").height / seen.height
    log("B slice from hash:", B.height, "S1; feature S1 inside it:", round(cover, 5))
    if cover < 0.999:
        OUT["notes"].append(f"hash B-slice check failed (cover {cover:.4f}); TGT ids = S1 with >=1 candidate")
        B = seen.join(pl.concat([df, dup]).select("s1", "country").unique(), on="s1")
    else:
        OUT["notes"].append(f"TGT ids = all non-dropped B-slice S1 of the country ({B.height} total), "
                            "incl. S1 with no stage-2 candidate")
    return df, dup, cols, B, read_ground_truth(dd)


def feature_shift(norm, dup, cols, d):
    """How much the density simulation moves each competition/context feature on the TGT country: standardised mean
    difference and a two-sample KS statistic (real, non-#dup rows only), plus pairs per S1 and positive rate."""
    comp = [c for c in cols if c.endswith("_c") or c.startswith("p1") or c in ("n_cand_c", "n_cand_q")]
    real = dup.filter(~pl.col("m").str.ends_with("#dup"))
    rows = []
    for c in comp:
        a = norm[c].drop_nulls().to_numpy(); b = real[c].drop_nulls().to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        sd = float(np.std(np.concatenate([a, b]))) or 1.0
        grid = np.unique(np.quantile(np.concatenate([a, b]), np.linspace(0, 1, 201)))
        ks = float(np.max(np.abs(np.searchsorted(np.sort(a), grid, "right") / len(a)
                                 - np.searchsorted(np.sort(b), grid, "right") / len(b))))
        rows.append({"direction": d, "feature": c, "mean_norm": round(float(a.mean()), 4),
                     "mean_dup": round(float(b.mean()), 4), "smd": round(float((b.mean() - a.mean()) / sd), 4),
                     "ks": round(ks, 4)})
    rows.sort(key=lambda r: -r["ks"])
    OUT["shift"] += rows
    OUT["notes"].append(f"{d} TGT density: normal {norm.height / norm['s1'].n_unique():.3f} pairs/S1 "
                        f"(pos rate {norm['y'].mean():.4f}) vs duplicated {dup.height / dup['s1'].n_unique():.3f} "
                        f"pairs/S1 (pos rate {dup['y'].mean():.4f}, #dup rows {dup.height - real.height})")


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



def run_direction(df, dup, cols, B, edges, src_c, tgt_c):
    """All configs for SRC(normal) -> TGT(duplicated). Returns what PL*+EM needs."""
    from ber.pipeline import prior_thresholds, decode_by_country, decode_f05
    d = f"{src_c}->{tgt_c}"
    log("=====", d)
    src = df.filter(pl.col("country") == src_c)
    if MAX_SRC_S1:
        keep = src.select("s1").unique().filter((pl.col("s1").hash(7) % 1_000_000) <
                                                MAX_SRC_S1 / src["s1"].n_unique() * 1_000_000)
        src = src.join(keep, on="s1", how="semi")
        OUT["notes"].append(f"{d}: SRC subsampled to {src['s1'].n_unique()} S1 (hash 7)")
    tr, va = src.filter(~pl.col("is_val")), src.filter(pl.col("is_val"))
    tgt = dup.filter(pl.col("country") == tgt_c)
    tgt_norm = df.filter(pl.col("country") == tgt_c)
    feature_shift(tgt_norm, tgt, cols, d)
    ids = B.filter(pl.col("country") == tgt_c).select("s1")
    ids_b = margin_buckets(tgt, ids)
    truth = edges.join(ids, on="s1", how="semi")
    va_ids = B.filter(pl.col("country") == src_c).join(va.select("s1").unique(), on="s1", how="semi").select("s1")
    va_truth = edges.join(va_ids, on="s1", how="semi")
    tgt_nolab = tgt.drop("y", "hard")          # everything label-free flows from this frame
    info = {"direction": d, "src_train_s1": tr["s1"].n_unique(), "src_val_s1": va["s1"].n_unique(),
            "tgt_s1": ids.height, "tgt_pairs": tgt.height, "true_tgt_pair_rate": float(tgt["y"].mean()),
            "true_tgt_normal_pair_rate": float(tgt_norm["y"].mean())}

    # ---- BASE: SRC model, single global decoder choice tuned on SRC validation
    trs, w = sample_rows(tr, "hard", "y", seed=1)
    bst = fit(trs, w, va, cols)
    pva = predict(bst, va, cols)
    vfr = va.select("s1", "m", "y").with_columns(pl.Series("p", pva))
    pi_s = float(tr["y"].mean())           # weighted easy-negative sampling keeps p calibrated to the unsampled rate
    info.update({"pi_s_src_train_rate": pi_s, "src_val_true_rate": float(va["y"].mean()),
                 "src_val_mean_p": float(pva.mean())})
    best = tune_global(vfr, va_ids, va_truth)
    info["base_choice"] = str(best[1]); info["src_val_f05"] = round(best[0], 5)
    p_base = predict(bst, tgt, cols)
    tp = tgt.select("s1", "m").with_columns(pl.Series("p", p_base))
    info["tgt_mean_p_base"] = float(p_base.mean())
    evaluate("BASE", d, apply_global(tp, best[1]), truth, ids_b)
    # reference: the same model/decoder on the NORMAL-density TGT (size of the density gap)
    ids_bn = margin_buckets(tgt_norm, ids)
    tpn = tgt_norm.select("s1", "m").with_columns(pl.Series("p", predict(bst, tgt_norm, cols)))
    evaluate("BASE@normalTGT", d, apply_global(tpn, best[1]), truth, ids_bn)
    # decoder control: BASE probabilities through his expected-F0.5 decoder (separates decoder from EM)
    evaluate("BASE-f05", d, decode_f05(tp, True), truth, ids_b)

    # ---- PRIOR: his exact 0.9757 decision rule (prior_thresholds from SRC val bands vs TGT band density,
    # TGT country treated as unlabelled, then exclusivity + per-country threshold)
    trc = B.filter(pl.col("country") == src_c).select("s1", "country")
    tec = B.filter(pl.col("country") == tgt_c).select("s1", "country")
    thr_c, _ = prior_thresholds(vfr, tp, trc, tec)
    info["prior_thr"] = thr_c
    evaluate("PRIOR", d, decode_by_country(tp, thr_c, tec), truth, ids_b)
    evaluate("PRIOR-FIXED", d, decode_by_country(tp, FIXED_THR, tec), truth, ids_b)

    # ---- EM (no hand thresholds): rescaled probs -> his expected-F0.5 decoder with exclusivity
    p_em, pi_t, iters = em_prior(p_base, pi_s)
    OUT["em"].append({"direction": d, "config": "EM", "pi_s": pi_s, "pi_t": pi_t, "iters": iters,
                      "true_tgt_pair_rate": info["true_tgt_pair_rate"], "tgt_mean_p_base": info["tgt_mean_p_base"]})
    log("EM pi_s", pi_s, "pi_t", pi_t, "iters", iters, "true", info["true_tgt_pair_rate"])
    evaluate("EM", d, decode_f05(tp.with_columns(pl.Series("p", p_em)), True), truth, ids_b)

    # ---- PL grid (one round); confidence from BASE probabilities on the duplicated TGT
    pl_probs = {}
    for hi in HI_GRID:
        pseudo, n_conf = pseudo_labels(tgt_nolab, p_base, hi)
        acc = pseudo.join(tgt.select("s1", "m", "y"), on=["s1", "m"])      # diagnostics only, after labelling
        pl_info = {"direction": d, "hi": hi, "confident_s1_frac": round(int(n_conf) / ids.height, 4),
                   "pseudo_pairs": pseudo.height, "pseudo_pos": int(pseudo["y_pl"].sum()),
                   "pseudo_label_acc": round(float((acc["y_pl"] == acc["y"]).mean()), 5) if acc.height else None}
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
    return {"tp": tp, "truth": truth, "ids_b": ids_b, "pl_probs": pl_probs, "d": d}


def write_report():
    """sim_report.md + metrics.json from everything collected so far (called even after a crash)."""
    L = ["# ta-sim (ber-big): EM prior shift + pseudo-labels under a decoy-density shift (LOCO)\n",
         f"Runtime {time.time() - T0:.0f}s. Features: kavyachetwani/ta-regen-train (his ber-big recipe, regenerated). "
         "SRC = normal density; TGT = decoy-duplicated (dup_near 5) = test-like. Stage-1 context was fitted on "
         "slice A containing BOTH countries.\n",
         "PRIOR = his prior_thresholds rule + exclusivity (the 0.9757 procedure); PRIOR-FIXED = literal US .90 / "
         "India .85. BASE@normalTGT = same model on normal-density TGT (reference only). Margin bucket = "
         "|p1_margin_c| of the S1's top stage-1 candidate.\n"]
    L += [f"- {n}" for n in OUT["notes"]]
    if OUT["configs"]:
        res = pl.DataFrame(OUT["configs"])
        with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=250, fmt_str_lengths=40):
            L += ["\n## F0.5 on ALL TGT S1\n```", str(res), "```"]
            base = res.filter(pl.col("config") == "PRIOR").select("direction", pl.col("f05").alias("prior"))
            if base.height:
                dl = res.join(base, on="direction").with_columns((pl.col("f05") - pl.col("prior")).round(5).alias("d"))
                L += ["\n## Delta vs PRIOR (gate: >= +0.001 in BOTH directions)\n```",
                      str(dl.pivot(on="direction", index="config", values="d")), "```"]
        res.write_csv(f"{W}/sim_results.csv")
    if OUT["shift"]:
        sh = pl.DataFrame(OUT["shift"])
        with pl.Config(tbl_rows=60, tbl_width_chars=200):
            L += ["\n## EM caveat: competition-feature shift, normal vs duplicated TGT (top 15 by KS per direction)\n```",
                  str(sh.sort("ks", descending=True).group_by("direction", maintain_order=True).head(15)), "```"]
    for k in ["info", "em", "pl"]:
        if OUT.get(k):
            L += [f"\n## {k}\n```", json.dumps(OUT[k], indent=1, default=str), "```"]
    open(f"{W}/sim_report.md", "w").write("\n".join(L))
    json.dump(OUT, open(f"{W}/metrics.json", "w"), indent=1, default=str)


def main():
    """Both directions, then PL*+EM for the PL config with the best mean F0.5 over the two directions."""
    setup_code()
    from ber.pipeline import decode_f05
    df, dup, cols, B, edges = load_inputs()
    keep = {}
    for src_c, tgt_c in [("US", "India"), ("India", "US")]:
        keep[(src_c, tgt_c)] = run_direction(df, dup, cols, B, edges, src_c, tgt_c)
        write_report()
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
