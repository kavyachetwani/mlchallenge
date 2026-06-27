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


BLOB = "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"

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
