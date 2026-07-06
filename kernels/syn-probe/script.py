"""syn-probe (STEP 0 of the synthetic-pair generator plan): inventory of every input the generator / stand-in needs. CPU.

Mounted (the CLI reported these readable; ber-usonly-train, ber-ceus-train, ber-us-nodense, ber-usonly-st and the
dataset ber-ce-data3 are 403 and cannot be mounted):
  jvmusic/ml-challenge                 raw data (country joined for reporting only)
  jvmusic/ber-ce-data, ber-ce-data2    CE training pairs (s1, m, y, a, b)   -> US-only pair pool for plan B
  jvmusic/ber-block-train/-test        s1n / s23n / cand
  jvmusic/ber-dense, ber-dense2        dense / reverse-dense routes
  jvmusic/ber-dec-train                val_scores (s1, m, y, p)
  jvmusic/ber-dec-test, ber-dec-test3  test_scores
  jvmusic/ber-ce-base2, ber-cescore-dec, ber-ce-fr-train   CE models + band scores
Writes progress.log, inventory.json, inventory.md, metrics.json (always, even on failure).
"""
import glob, json, os, resource, sys, time, traceback

import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
OUT = {"status": "started", "files": [], "dirs": {}, "checks": {}}
BAND = (0.02, 0.998)
SKIP = (".safetensors", ".bin", ".pt", ".cbm", ".pkl", ".npy", ".json.gz")


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOGF.write(line + "\n"); LOGF.flush()


def find(pattern):
    """All paths under /kaggle/input matching a recursive glob."""
    return sorted(set(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)))


def describe_file(path):
    """Size + schema + rows + 2 sample rows for parquet/tsv (text truncated); size only otherwise."""
    d = {"path": path, "size_mb": round(os.path.getsize(path) / 1e6, 2)}
    try:
        if path.endswith(".parquet"):
            lf = pl.scan_parquet(path)
            d["schema"] = {k: str(v) for k, v in lf.collect_schema().items()}
            d["rows"] = lf.select(pl.len()).collect().item()
            d["sample"] = [{k: (v[:100] if isinstance(v, str) else v) for k, v in r.items()}
                           for r in lf.head(2).collect().to_dicts()]
        elif path.endswith(".tsv") and d["size_mb"] < 3000:
            lf = pl.scan_csv(path, separator="\t", quote_char=None, infer_schema=False)
            d["schema"] = list(lf.collect_schema().keys())
            d["rows"] = lf.select(pl.len()).collect().item()
    except Exception as e:                                        # one unreadable file must not stop the probe
        d["error"] = repr(e)[:300]
    return d


def inventory():
    """Walk /kaggle/input: describe tables, list model dirs (config files), skip weights."""
    for root, dirs, files in os.walk("/kaggle/input"):
        if any(f in files for f in ("config.json",)):
            OUT["dirs"][root] = sorted(files)
        for f in sorted(files):
            p = os.path.join(root, f)
            if f.endswith(SKIP) or "tfevents" in f:
                OUT["files"].append({"path": p, "size_mb": round(os.path.getsize(p) / 1e6, 2), "skipped": True})
                continue
            if f.endswith((".parquet", ".tsv")):
                OUT["files"].append(describe_file(p))
            else:
                OUT["files"].append({"path": p, "size_mb": round(os.path.getsize(p) / 1e6, 2)})
    log("files found:", len(OUT["files"]), "model dirs:", list(OUT["dirs"]))


def train_s1():
    """Train S1 -> country (reporting only)."""
    p = find("dataset/train/train_source1.tsv")[0]
    return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=["entity_id", "country"]).rename({"entity_id": "s1"})


def check_ce_data(trc):
    """CE pair pools by country (plan B: US-only e5-small CE)."""
    res = {}
    for ds in ["ber-ce-data", "ber-ce-data2"]:
        for p in find(f"datasets/jvmusic/{ds}/**/*.parquet"):
            d = pl.scan_parquet(p)
            cols = d.collect_schema().names()
            if "s1" not in cols:
                continue
            cs = ["s1"] + (["y"] if "y" in cols else [])
            t = d.select(cs).collect().join(trc, on="s1", how="left")
            agg = [pl.len().alias("pairs"), pl.col("s1").n_unique().alias("s1")]
            if "y" in cols:
                agg.append(pl.col("y").mean().round(3).alias("pos_rate"))
            g = t.group_by("country").agg(agg).sort("country")
            res[p.replace("/kaggle/input/", "")] = g.to_dicts()
            log(ds, os.path.basename(p), g.to_dicts())
    OUT["checks"]["ce_data_by_country"] = res


def check_val(trc):
    """dec val_scores: rows, S1 and band by country; hash split reproducibility on this polars version."""
    p = [x for x in find("val_scores.parquet") if "ber-dec-train" in x]
    if not p:
        OUT["checks"]["val"] = "NOT FOUND"; return
    va = pl.read_parquet(p[0])
    assert va.height == va.select("s1", "m").unique().height, "duplicate (s1, m) in val_scores"
    va = va.join(trc, on="s1", how="left")
    band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
    g = va.group_by("country").agg(pl.len().alias("pairs"), pl.col("s1").n_unique().alias("s1"),
                                   band.sum().alias("band"), pl.col("y").sum().alias("pos")).sort("country")
    ids = va.select("s1").unique().with_columns((pl.col("s1").hash(11) % 1000).alias("h"),
                                                (pl.col("s1").hash(13) % 10).alias("v"))
    rep = {"frac_in_B_450_900": round(float(ids["h"].is_between(450, 899).mean()), 4),
           "frac_isval": round(float((ids["v"] == 0).mean()), 4)}
    log("val_scores", p[0], g.to_dicts(), "hash reproducibility", rep)
    OUT["checks"]["val"] = {"path": p[0], "by_country": g.to_dicts(), "hash_repro": rep, "polars": pl.__version__}


def check_work():
    """Presence + row counts of the block/dense work tables the generator and plan B need."""
    need = ["train_s1n.parquet", "train_s23n.parquet", "train_cand.parquet", "train_dense.parquet", "train_dense_rev.parquet",
            "test_s1n.parquet", "test_s23n.parquet", "test_cand.parquet", "test_dense.parquet", "test_dense_rev.parquet",
            "test_scores.parquet", "ce_val.parquet", "ce_test.parquet"]
    OUT["checks"]["work"] = {n: [x.replace("/kaggle/input/", "") for x in find(n)] for n in need}
    for n, v in OUT["checks"]["work"].items():
        log(n, v)


def main():
    """Run every probe step; each step independent."""
    log("python", sys.version.split()[0], "polars", pl.__version__)
    log("mounted:", sorted(glob.glob("/kaggle/input/*/*/*")))
    inventory()
    trc = train_s1(); log("train S1", trc.height)
    for name, fn in [("work", check_work), ("val", lambda: check_val(trc)), ("ce_data", lambda: check_ce_data(trc))]:
        try:
            fn()
        except Exception:
            OUT["checks"][name + "_error"] = traceback.format_exc(); log(traceback.format_exc())
    OUT["status"] = "ok"


def write_md():
    """Human-readable inventory table."""
    L = ["| path | MB | rows | columns |", "|---|---|---|---|"]
    for f in OUT["files"]:
        cols = f.get("schema", "")
        cols = ", ".join(cols.keys() if isinstance(cols, dict) else cols)
        L.append(f"| {f['path'].replace('/kaggle/input/', '')} | {f['size_mb']} | {f.get('rows', '')} | {cols}"
                 f"{' ERR ' + f['error'] if 'error' in f else ''} |")
    open(f"{W}/inventory.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["status"] = "error"; OUT["error"] = traceback.format_exc(); log(OUT["error"])
    finally:
        OUT["runtime_s"] = round(time.time() - T0)
        json.dump(OUT, open(f"{W}/inventory.json", "w"), indent=1, default=str)
        json.dump({k: OUT[k] for k in ("status", "runtime_s", "checks", "dirs")}, open(f"{W}/metrics.json", "w"), indent=1, default=str)
        try:
            write_md()
        except Exception:
            log(traceback.format_exc())
        log("DONE", OUT["status"])
