"""s3-probe (STEP 0 of the stage-3 stacker): inventory every score table accessible for the stacker, CPU only.

Mounted inputs (only the ones kavyachetwani can read; his ber-dec-train / ber-cescore-dec / ber-ce* kernels are
private -> 403 and cannot be mounted):
  jvmusic/ml-challenge            raw competition data (test S1 country for per-country counts only, never a feature)
  jvmusic/ber-probes              every submitted TSV (rate matching / diffs later)
  jvmusic/ber-dec-test            dec test stage-2 scores (s1, m, p)
  jvmusic/ber-big-test            big test scores (reference only)
  kavyachetwani/ce-train          my CE: ce_holdout.parquet (fold-0 holdout of the 400K hash sample) + model
  kavyachetwani/ce-infer          my CE: ce_test.parquet (top-10 tok+dense candidates per test S1)
  kavyachetwani/kb-train-v2       oof_predictions.parquet -> the 400K S1 sample my CE was drawn from

Writes progress.log, inventory.json, inventory.md, metrics.json (always, even on failure).
"""
import glob, json, os, resource, sys, time, traceback

import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
OUT = {"status": "started", "files": [], "checks": {}}
BAND = (0.02, 0.998)


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOGF.write(line + "\n"); LOGF.flush()


def find(pattern):
    """All paths under /kaggle/input matching a recursive glob."""
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def describe_file(path):
    """Size + schema + rows + 3 sample rows for parquet/tsv; size only for anything else."""
    d = {"path": path, "size_mb": round(os.path.getsize(path) / 1e6, 2)}
    try:
        if path.endswith(".parquet"):
            lf = pl.scan_parquet(path)
            d["schema"] = {k: str(v) for k, v in lf.collect_schema().items()}
            d["rows"] = lf.select(pl.len()).collect().item()
            d["sample"] = lf.head(3).collect().to_dicts()
        elif path.endswith(".tsv"):
            lf = pl.scan_csv(path, separator="\t", quote_char=None, infer_schema=False)
            d["schema"] = list(lf.collect_schema().keys())
            d["rows"] = lf.select(pl.len()).collect().item()
            d["sample"] = [{k: (v[:120] if isinstance(v, str) else v) for k, v in r.items()}
                           for r in lf.head(3).collect().to_dicts()]
    except Exception as e:                                           # keep going: one bad file must not stop the probe
        d["error"] = repr(e)
    return d


def inventory():
    """Walk /kaggle/input and describe every file (skipping model weights / tensorboard / chunk files)."""
    skip = (".safetensors", ".cbm", ".tfevents", ".pkl")
    for root, _, files in os.walk("/kaggle/input"):
        for f in sorted(files):
            p = os.path.join(root, f)
            if f.endswith(skip) or "tfevents" in f or "/chunks/" in p or f.startswith("chunk_"):
                OUT["files"].append({"path": p, "size_mb": round(os.path.getsize(p) / 1e6, 2), "skipped": True})
                continue
            OUT["files"].append(describe_file(p))
    log("files found:", len(OUT["files"]))


def test_country():
    """Test S1 -> country from the raw test_source1.tsv (grouping only)."""
    p = find("test/test_source1.tsv")[0]
    return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=["entity_id", "country"]) \
        .rename({"entity_id": "s1"})


def check_dec_test(tec):
    """dec test scores: rows, duplicates, band size, per-country pairs/band per S1."""
    paths = [p for p in find("test_scores.parquet") if "ber-dec-test" in p]
    if not paths:
        OUT["checks"]["dec_test"] = "NOT FOUND"; log("dec test scores NOT FOUND"); return None
    ts = pl.read_parquet(paths[0], columns=["s1", "m", "p"])
    n, nu = ts.height, ts.select("s1", "m").unique().height
    log("dec test_scores", paths[0], "rows", n, "unique (s1,m)", nu)
    ts = ts.join(tec, on="s1", how="left")
    log("  after country join rows", ts.height, "null country", ts["country"].null_count())
    band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
    per = (ts.group_by("country").agg(pl.len().alias("pairs"), pl.col("s1").n_unique().alias("s1_with_pairs"),
                                      band.sum().alias("band_pairs"), (pl.col("p") >= BAND[1]).sum().alias("conf_pos"))
           .join(tec.group_by("country").agg(pl.len().alias("s1_all")), on="country")
           .with_columns((pl.col("band_pairs") / pl.col("s1_all")).round(3).alias("band_per_s1"),
                         (pl.col("conf_pos") / pl.col("s1_all")).round(3).alias("conf_per_s1"))
           .sort("country"))
    log(per)
    OUT["checks"]["dec_test"] = {"path": paths[0], "rows": n, "unique_pairs": nu, "band_rows": int(ts.filter(band).height),
                                 "per_country": per.to_dicts()}
    return ts


def check_probes(tec):
    """Per probe TSV and country: % S1 matched, matches per S1, and diff vs the best LB file."""
    files = [p for p in find("matching_results_*.tsv")]
    best = [p for p in files if p.endswith("matching_results_dec_cebase_frv2_frce.tsv")]
    res = {}

    def load(p):
        """Exploded (s1, m) pairs of one matching_results TSV."""
        d = pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False).rename(
            {"source1_entity_id": "s1", "matched_entity_ids": "m"})
        return d.with_columns(pl.col("m").fill_null("").str.split(",")).explode("m").filter(pl.col("m") != "")

    ref = load(best[0]) if best else None
    for p in files:
        d = load(p)
        g = d.group_by("s1").agg(pl.len().alias("k")).join(tec, on="s1", how="right").with_columns(pl.col("k").fill_null(0))
        per = g.group_by("country").agg((pl.col("k") > 0).mean().round(4).alias("pct_s1_matched"),
                                        pl.col("k").mean().round(4).alias("matches_per_s1")).sort("country")
        row = {"pairs": d.height, "per_country": per.to_dicts()}
        if ref is not None:
            a = d.group_by("s1").agg(pl.col("m").sort().str.join(",").alias("a"))
            b = ref.group_by("s1").agg(pl.col("m").sort().str.join(",").alias("b"))
            j = tec.join(a, on="s1", how="left").join(b, on="s1", how="left").with_columns(
                (pl.col("a").fill_null("") != pl.col("b").fill_null("")).alias("chg"))
            row["pct_s1_changed_vs_best"] = j.group_by("country").agg(pl.col("chg").mean().round(4)).sort("country").to_dicts()
        res[os.path.basename(p)] = row
        log("probe", os.path.basename(p), row["per_country"])
    OUT["checks"]["probes"] = res


def check_my_ce(ts):
    """My CE: training-S1 set = kb-train-v2 400K sample minus the ce-train holdout fold; coverage of dec's test band."""
    oof = find("oof_predictions.parquet"); hold = find("ce_holdout.parquet"); cet = [p for p in find("ce_test.parquet") if "ce-infer" in p]
    c = {"oof": oof, "holdout": hold, "ce_test": cet}
    if oof and hold:
        sample = pl.scan_parquet(oof[0]).select("s1").unique().collect()
        ho = pl.scan_parquet(hold[0]).select("s1").unique().collect()
        c["sample_s1"] = sample.height; c["holdout_s1"] = ho.height
        c["holdout_in_sample"] = ho.join(sample, on="s1").height
        c["train_s1_est"] = sample.height - c["holdout_in_sample"]
        log("my CE sample S1", sample.height, "holdout S1", ho.height, "holdout within sample", c["holdout_in_sample"])
    if cet and ts is not None:
        ce = pl.scan_parquet(cet[0]).collect_schema()
        c["ce_test_schema"] = {k: str(v) for k, v in ce.items()}
        cols = list(ce.keys())
        s1c = "s1_id" if "s1_id" in cols else "s1"; mc = "cand_id" if "cand_id" in cols else "m"
        mine = pl.read_parquet(cet[0], columns=[s1c, mc]).rename({s1c: "s1", mc: "m"})
        c["ce_test_rows"] = mine.height
        band = ts.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])).select("s1", "m", "country")
        cov = band.join(mine.with_columns(pl.lit(1).alias("hit")), on=["s1", "m"], how="left")
        c["band_coverage_by_country"] = cov.group_by("country").agg(pl.col("hit").is_not_null().mean().round(4)).sort("country").to_dicts()
        allcov = ts.select("s1", "m").join(mine.with_columns(pl.lit(1).alias("hit")), on=["s1", "m"], how="left")
        c["all_pairs_coverage"] = round(float(allcov["hit"].is_not_null().mean()), 4)
        log("my CE coverage of dec test band", c["band_coverage_by_country"], "all dec pairs", c["all_pairs_coverage"])
    OUT["checks"]["my_ce"] = c


def write_md():
    """Human-readable inventory table."""
    L = ["| path | MB | rows | columns |", "|---|---|---|---|"]
    for f in OUT["files"]:
        cols = f.get("schema", "")
        cols = ", ".join(cols.keys() if isinstance(cols, dict) else cols)
        L.append(f"| {f['path'].replace('/kaggle/input/', '')} | {f['size_mb']} | {f.get('rows', '')} | {cols}{' ERR ' + f['error'] if 'error' in f else ''} |")
    open(f"{W}/inventory.md", "w").write("\n".join(L) + "\n")


def main():
    """Run every probe step; each step is independent so a failure in one still leaves the others."""
    log("python", sys.version.split()[0], "polars", pl.__version__)
    log("mounted top dirs:", sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*")))
    inventory()
    tec = test_country(); log("test S1", tec.height, tec.group_by("country").len().sort("country").to_dicts())
    ts = None
    for name, fn in [("dec_test", lambda: check_dec_test(tec)), ("probes", lambda: check_probes(tec))]:
        try:
            r = fn(); ts = r if name == "dec_test" else ts
        except Exception:
            OUT["checks"][name + "_error"] = traceback.format_exc(); log(traceback.format_exc())
    try:
        check_my_ce(ts)
    except Exception:
        OUT["checks"]["my_ce_error"] = traceback.format_exc(); log(traceback.format_exc())
    OUT["private_needed"] = ["jvmusic/ber-dec-train (val_scores.parquet)", "jvmusic/ber-cescore-dec (ce_val/ce_test small CE)",
                             "jvmusic/ber-ce-base (ce_val/ce_test base CE)", "jvmusic/ber-ce-fr-train (France ce_test)",
                             "jvmusic/ber-ce-data (train.parquet s1 = CE-training S1)", "jvmusic/ber-dec-test3 (France v2 p)"]
    OUT["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["status"] = "error"; OUT["error"] = traceback.format_exc(); log(OUT["error"])
    finally:
        OUT["runtime_s"] = round(time.time() - T0)
        json.dump(OUT, open(f"{W}/inventory.json", "w"), indent=1, default=str)
        json.dump({k: OUT[k] for k in ("status", "runtime_s", "checks")}, open(f"{W}/metrics.json", "w"), indent=1, default=str)
        try:
            write_md()
        except Exception:
            log(traceback.format_exc())
        log("DONE", OUT["status"])
