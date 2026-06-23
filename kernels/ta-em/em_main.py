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
