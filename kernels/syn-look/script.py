"""syn-look: dump labelled TRAIN families (S1 + true matches + nearby decoys) for US and India, to design the
generator's operation catalog. CPU. Train labels only; no test records are read.

Family of an S1 = every S2/S3 record whose reverse-dense rank-1 S1 is this S1 (train_dense_rev, rdense_rank == 1),
tagged MATCH (GT pair with this S1), OTHER (GT pair with another S1) or DECOY (in no GT pair).
Writes families.txt, family_stats.json, progress.log, metrics.json.
"""
import glob, json, os, resource, time, traceback

import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(p):
    """Unique input path for a recursive glob."""
    h = sorted(set(glob.glob(f"/kaggle/input/**/{p}", recursive=True))); assert len(h) == 1, (p, h); return h[0]


def main():
    """Build families for a random sample of S1 per country and print them."""
    s1 = pl.read_parquet(find("ber-block-train/work/train_s1n.parquet"), columns=["entity_id", "business_name", "business_address", "country"]).with_row_index("qi")
    s23 = pl.read_parquet(find("ber-block-train/work/train_s23n.parquet"), columns=["entity_id", "business_name", "business_address", "src"]).with_row_index("ci")
    gt = (pl.read_csv(find("dataset/train/train_ground_truth.tsv"), separator="\t", quote_char=None, infer_schema=False)
          .select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
          .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    log("S1", s1.height, "S23", s23.height, "GT edges", gt.height)
    rev = pl.scan_parquet(find("ber-dense2/work/train_dense_rev.parquet")).filter(pl.col("rdense_rank") == 1).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32), "rdense_score").collect()
    matched = gt.select("m").unique().with_columns(pl.lit(True).alias("in_gt"))
    fam = (rev.join(s1.select("qi", pl.col("entity_id").alias("s1")), on="qi").join(s23.select("ci", pl.col("entity_id").alias("m")), on="ci")
           .join(gt.with_columns(pl.lit(True).alias("own")), on=["s1", "m"], how="left").join(matched, on="m", how="left")
           .with_columns(pl.when(pl.col("own")).then(pl.lit("MATCH")).when(pl.col("in_gt")).then(pl.lit("OTHER")).otherwise(pl.lit("DECOY")).alias("tag")))
    cnt = fam.join(s1.select("qi", "country"), on="qi").group_by("country", "tag").len().sort("country", "tag")
    log(cnt.to_dicts()); M["tags"] = cnt.to_dicts()
    ns1 = s1.group_by("country").len().to_dicts(); M["s1_by_country"] = ns1
    # decoys per S1 and how many S1 have a decoy
    per = fam.group_by("qi").agg((pl.col("tag") == "DECOY").sum().alias("d"), (pl.col("tag") == "MATCH").sum().alias("mm")).join(s1.select("qi", "country"), on="qi")
    M["decoy_hist"] = per.group_by("country", "d").len().sort("country", "d").to_dicts()
    M["match_hist"] = per.group_by("country", "mm").len().sort("country", "mm").to_dicts()
    out = open(f"{W}/families.txt", "w")
    for c in ["US", "India"]:
        pick = per.filter((pl.col("country") == c) & (pl.col("d") > 0)).sample(150, seed=1)["qi"]
        pick = pl.concat([pick, per.filter((pl.col("country") == c) & (pl.col("d") == 0)).sample(30, seed=1)["qi"]])
        f = fam.filter(pl.col("qi").is_in(pick.implode())).join(s23.select("ci", "business_name", "business_address", "src"), on="ci").sort("qi", "tag")
        for (qi,), g in f.group_by("qi", maintain_order=True):
            r = s1.row(int(qi), named=True)
            out.write(f"\n=== {c} {r['entity_id']} | {r['business_name']} | {r['business_address']}\n")
            for x in g.iter_rows(named=True):
                out.write(f"  {x['tag']:5s} {x['src']} {x['rdense_score']:.3f} | {x['business_name']} | {x['business_address']}\n")
    out.close()
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
