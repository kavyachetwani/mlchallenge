"""ta-em: Saerens EM prior shift on the REAL test scores of Jivansh's ber-big model (no retraining), CPU.

Input: jvmusic/ber-big-test work/test_scores.parquet (s1, m, p after his stage-2 filter); country from
jvmusic/ber-block-test work/test_s1n.parquet (grouping only). If jvmusic/ber-big-train is attached, pi_s comes from
its val_scores.parquet; otherwise from an approximation (see PI_S_APPROX) and is labelled as such.

Variants (full submissions, his io.write_id_lists writer, official validator):
  V0  his 0.9757 rule: exclusivity + per-country thresholds US .90 / India .85 / France .97 on raw p
  V1  EM-rescaled p -> exclusivity + per-country thresholds from his prior-threshold logic (band precision >= 0.78)
  V2  EM-rescaled p -> his expected-F0.5 decoder with exclusivity (no hand thresholds)
"""
import base64, glob, io, json, os, shutil, subprocess, sys, tarfile, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
OUT = {"notes": [], "em": [], "variants": {}}
V0_THR = {"US": 0.90, "India": 0.85, "France": 0.97}     # EXPERIMENTS.md LB table for the 0.9757 upload
# cfg-free pi_s: ber-big stage 2 sees ~4.3 candidates per S1 (EXPERIMENTS, s2_topk 15 / p1>=0.005) and ~3.41 true
# matches per non-singleton-weighted S1 (3.46 matches/S1 x ~0.985 blocking recall) -> ~0.79. Easy negatives were
# sampled at 0.25 with weight 4, so the model is calibrated to the UNSAMPLED rate: no further correction.
PI_S_APPROX = 0.79
PI_S_SENS = [0.75, 0.77, 0.79, 0.81, 0.83]


def log(*a):
    """Timestamped print."""
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def setup_code():
    """Extract his src/ber (embedded), install his deps, import-check."""
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(W)
    subprocess.run("pip install -q sparse_dot_topn indic_transliteration rapidfuzz polars", shell=True)
    sys.path.insert(0, f"{W}/code/src")
    import ber.pipeline, ber.io, ber.metric      # noqa: F401  fail fast


def find(pattern):
    """All paths under /kaggle/input matching a recursive glob."""
    return glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)


def em_prior(p, pi_s, max_iter=100, tol=1e-6):
    """Saerens-Latinne-Decaestecker EM: re-estimate the positive rate pi_t of pairs whose posteriors p are calibrated
    to prior pi_s, and rescale them. Returns (rescaled p, pi_t, iterations)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    pi_t, it = pi_s, 0
    for it in range(1, max_iter + 1):
        a = (pi_t / pi_s) * p
        q = a / (a + ((1 - pi_t) / (1 - pi_s)) * (1 - p))
        new = float(q.mean())
        done = abs(new - pi_t) < tol
        pi_t = new
        if done:
            break
    a = (pi_t / pi_s) * p
    return (a / (a + ((1 - pi_t) / (1 - pi_s)) * (1 - p))).astype(np.float32), pi_t, it


def get_pi_s():
    """pi_s from ber-big-train val_scores if attached (mean p vs true rate), else the documented approximation."""
    vs = [f for f in find("val_scores.parquet") if "ber-big-train" in f]
    if vs:
        v = pl.read_parquet(vs[0])
        rate, mp = float(v["y"].mean()), float(v["p"].mean())
        OUT["pi_s"] = {"source": vs[0], "val_true_rate": rate, "val_mean_p": mp, "used": rate}
        cfg = find("ber-big-train/**/cfg.json")
        if cfg:
            OUT["big_train_cfg"] = json.load(open(cfg[0]))
        return rate, v
    OUT["pi_s"] = {"source": "APPROXIMATION (ber-big-train not attached)", "used": PI_S_APPROX,
                   "derivation": "3.46 matches/S1 x 0.985 recall / ~4.3 stage-2 candidates per S1; neg sampling "
                                 "0.25 is weight-corrected so no extra correction"}
    return PI_S_APPROX, None


def band_thresholds(tab, country, min_prec=0.78):
    """His prior-threshold logic applied to EM-calibrated test probabilities: per country, walk his PRIOR_EDGES bands
    from the top down; a band's precision is estimated by its mean calibrated p; the threshold is the lowest edge
    above which every band clears min_prec (same stopping rule as ber.pipeline.prior_thresholds)."""
    from ber.pipeline import PRIOR_EDGES as E
    band = pl.lit(None, pl.Float64)
    for lo, hi in zip(E[:-1], E[1:]):
        band = pl.when((pl.col("p") >= lo) & (pl.col("p") < hi)).then(pl.lit(lo)).otherwise(band)
    est = (tab.filter(pl.col("p") >= E[0]).join(country, on="s1").with_columns(band.alias("band"))
           .group_by("country", "band").agg(pl.col("p").mean().alias("prec"), pl.len().alias("pairs"))
           .sort("country", "band", descending=[False, True]))
    thr = {}
    for c in est["country"].unique().to_list():
        t = 0.99
        for b, pr in est.filter(pl.col("country") == c).select("band", "prec").iter_rows():
            if pr < min_prec:
                break
            t = b
        thr[c] = t
    return thr, est


def write_variant(name, pred, tab, s1_ids, validator, test_dir):
    """Write output/{matching_results,candidate_pairs}.tsv with his writer and run the official validator."""
    from ber.io import write_id_lists
    d = f"{W}/{name}/output"
    os.makedirs(d, exist_ok=True)
    write_id_lists(f"{d}/candidate_pairs.tsv", s1_ids, tab.select("s1", "m"), "candidate_entity_ids")
    write_id_lists(f"{d}/matching_results.tsv", s1_ids, pred, "matched_entity_ids")
    r = subprocess.run([sys.executable, validator, "--matching", f"{d}/matching_results.tsv",
                        "--candidate", f"{d}/candidate_pairs.tsv", "--test-dir", test_dir],
                       capture_output=True, text=True)
    txt = (r.stdout + r.stderr)[-1500:]
    ok = r.returncode == 0 and "PASS" in r.stdout
    OUT["variants"].setdefault(name, {})["validator"] = {"rc": r.returncode, "pass": ok, "tail": txt}
    log(name, "validator rc", r.returncode, txt[-300:])


def summarise(name, pred, country, ref=None):
    """Per country: % S1 with >=1 match, avg matches per S1, and # S1 whose predicted set differs from ref."""
    sets = pred.group_by("s1").agg(pl.col("m").sort().str.join(",").alias("ms"))
    d = country.join(sets, on="s1", how="left").with_columns(pl.col("ms").fill_null(""))
    rows = []
    rsets = None
    if ref is not None:
        rsets = ref.group_by("s1").agg(pl.col("m").sort().str.join(",").alias("ms_ref"))
        d = d.join(rsets, on="s1", how="left").with_columns(pl.col("ms_ref").fill_null(""))
    for c in sorted(d["country"].unique().to_list()):
        x = d.filter(pl.col("country") == c)
        n = x.height
        npairs = pred.join(x.select("s1"), on="s1", how="semi").height
        r = {"variant": name, "country": c, "n_s1": n,
             "pct_s1_matched": round(100 * (x["ms"] != "").sum() / n, 3), "avg_matches_per_s1": round(npairs / n, 4)}
        if rsets is not None:
            r["s1_changed_vs_ref"] = int((x["ms"] != x["ms_ref"]).sum())
            r["pct_changed"] = round(100 * r["s1_changed_vs_ref"] / n, 3)
        rows.append(r)
    return rows


def read_matching(path):
    """Read a matching_results.tsv into exploded (s1, m) pairs."""
    t = pl.read_csv(path, separator="\t", quote_char=None, schema_overrides={"source1_entity_id": pl.Utf8,
                                                                              "matched_entity_ids": pl.Utf8})
    return (t.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def main():
    """Load scores, run EM per country, build V0/V1/V2, validate, and write the diff report."""
    setup_code()
    from ber.pipeline import decode_by_country, decode_f05, prior_thresholds
    ts = [f for f in find("test_scores.parquet") if "ber-big-test" in f][0]
    tab = pl.read_parquet(ts).select("s1", "m", pl.col("p").cast(pl.Float32))
    s1n = [f for f in find("test_s1n.parquet") if "ber-block-test" in f][0]
    country = pl.read_parquet(s1n, columns=["entity_id", "country"]).rename({"entity_id": "s1"})
    s1_ids = country["s1"].to_list()
    test_dir = os.path.dirname(find("dataset/test/test_source1.tsv")[0])
    validator = find("validate_submission.py")[0]
    log("test_scores", tab.shape, "S1", len(s1_ids), "validator", validator)
    tab = tab.join(country, on="s1", how="left")
    OUT["test_pairs_by_country"] = tab.group_by("country").agg(pl.len(), pl.col("p").mean().alias("mean_p")).to_dicts()

    pi_s, val = get_pi_s()
    log("pi_s", OUT["pi_s"])
    # EM per country (country only groups the prior); sensitivity of pi_t to pi_s
    p_em = np.zeros(tab.height, np.float32)
    for c in sorted(tab["country"].unique().to_list()):
        idx = np.where((tab["country"] == c).to_numpy())[0]
        p = tab["p"].to_numpy()[idx]
        q, pi_t, it = em_prior(p, pi_s)
        p_em[idx] = q
        sens = {str(ps): round(em_prior(p, ps)[1], 5) for ps in PI_S_SENS}
        row = {"country": c, "pairs": len(idx), "pi_s": pi_s, "pi_t": pi_t, "iters": it,
               "mean_p_before": float(p.mean()), "mean_p_after": float(q.mean()), "pi_t_by_pi_s": sens}
        OUT["em"].append(row)
        log("EM", row)
    tem = tab.with_columns(pl.Series("p", p_em))
    tem.select("s1", "m", pl.col("p").alias("p_em")).with_columns(tab["p"].alias("p_raw"), tab["country"]) \
        .write_parquet(f"{W}/test_probs.parquet")

    preds = {}
    preds["V0"] = decode_by_country(tab.select("s1", "m", "p"), V0_THR, country)
    if val is not None:     # the real prior_thresholds, fed EM-rescaled test p (validation bands from ber-big-train)
        trc = pl.read_parquet(find("train_s1n.parquet")[0], columns=["entity_id", "country"]).rename({"entity_id": "s1"})
        thr1, est1 = prior_thresholds(val, tem.select("s1", "m", "p"), trc, country)
        OUT["notes"].append("V1 thresholds: ber.pipeline.prior_thresholds(val_scores of ber-big-train, EM test p)")
    else:
        thr1, est1 = band_thresholds(tem.select("s1", "m", "p"), country)
        OUT["notes"].append("V1 thresholds: his band/stop rule with band precision = mean EM-calibrated p "
                            "(val_scores not attached)")
    OUT["v1_thresholds"] = thr1
    OUT["v1_band_table"] = est1.to_dicts()
    # also report what his rule gives on RAW p with the same estimator (context for V0's hand thresholds)
    OUT["raw_band_thresholds"] = band_thresholds(tab.select("s1", "m", "p"), country)[0]
    log("V1 thresholds", thr1, "raw-p band thresholds", OUT["raw_band_thresholds"])
    preds["V1"] = decode_by_country(tem.select("s1", "m", "p"), thr1, country)
    preds["V2"] = decode_f05(tem.select("s1", "m", "p"), True)

    rows = []
    orig = [f for f in find("matching_results.tsv") if "ber-big-test" in f]
    ref_orig = read_matching(orig[0]) if orig else None
    for name, pred in preds.items():
        write_variant(name, pred, tab, s1_ids, validator, test_dir)
        rows += summarise(name, pred, country, ref=preds["V0"] if name != "V0" else ref_orig)
        OUT["variants"][name]["pairs"] = pred.height
    OUT["diff"] = rows
    if ref_orig is not None:
        rows += summarise("ber-big-test output (cfg decoder)", ref_orig, country)


def write_report():
    """diff_report.md + metrics.json from whatever was produced (called even after a crash)."""
    L = ["# ta-em: EM prior shift on ber-big test scores\n", f"Runtime {time.time() - T0:.0f}s\n",
         f"pi_s: `{json.dumps(OUT.get('pi_s'))}`\n", "V0 = US .90 / India .85 / France .97 on raw p (EXPERIMENTS LB row).\n"]
    L += [f"- {n}" for n in OUT["notes"]]
    if OUT["em"]:
        L += ["\n## EM per country\n```", json.dumps(OUT["em"], indent=1), "```"]
    L += [f"\nV1 thresholds: `{OUT.get('v1_thresholds')}`; his band rule on RAW p: `{OUT.get('raw_band_thresholds')}`\n"]
    if OUT.get("diff"):
        with pl.Config(tbl_rows=50, tbl_cols=12, tbl_width_chars=220, fmt_str_lengths=40):
            L += ["## Diff (V1/V2 changed-S1 counts are vs V0; V0's are vs ber-big-test's own matching_results.tsv)\n```",
                  str(pl.DataFrame(OUT["diff"])), "```"]
    L += ["\n## Validator\n```", json.dumps({k: v.get("validator", {}).get("pass") for k, v in OUT["variants"].items()}),
          "```"]
    open(f"{W}/diff_report.md", "w").write("\n".join(L))
    json.dump(OUT, open(f"{W}/metrics.json", "w"), indent=1, default=str)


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
