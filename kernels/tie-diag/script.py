"""tie-diag: can generator structure break same-name ties for EMPTY-address records? (train labels, diagnostic only)

1. Per-S1 source balance of true matches (S2 vs S3 counts): joint distribution, |n2 - n3|.
2. Empty-address true matches whose name_core is shared by 2+ S1 of the same country (the ties the pipeline leaves
   unclaimed). For each, rank the same-name S1 by structural rules computed from the S1's OTHER non-empty-address true
   matches (a proxy for what the pipeline already claims, ~97% recall on those):
     R_src   fewest matches in the record's source      R_def  largest deficit: (other source) - (record's source)
     R_tot   fewest matches overall                      R_legal same canonical legal form as the record
   Report accuracy (owner picked) on 2-way / 3+-way ties and coverage (no tie in the rule).
"""
import glob, json, time, traceback
import polars as pl

W = "/kaggle/working"; T0 = time.time(); M = {}
LOGF = open(f"{W}/progress.log", "a")


def log(*a):
    """Timestamped log line."""
    s = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


def find(name, sub=""):
    """First /kaggle/input path ending with name and containing sub."""
    return sorted(h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if sub in h)[0]


def main():
    gt = pl.read_csv(find("train_ground_truth.tsv"), separator="\t", quote_char=None, infer_schema=False)
    truth = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
             .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    s1 = pl.read_parquet(find("train_s1n.parquet", "ber-block-train"), columns=["entity_id", "country", "name_core", "name_legal"])
    s23 = pl.read_parquet(find("train_s23n.parquet", "ber-block-train"), columns=["entity_id", "src", "name_core", "name_legal", "addr_clean"])
    t = (truth.join(s23.rename({"entity_id": "m", "name_core": "nc_m", "name_legal": "lg_m"}), on="m")
         .with_columns((pl.col("addr_clean").fill_null("") == "").alias("emp")))
    log("truth", t.height)
    # 1. source balance per S1
    per = t.group_by("s1").agg((pl.col("src") == 2).sum().cast(pl.Int64).alias("n2"), (pl.col("src") == 3).sum().cast(pl.Int64).alias("n3"))
    per = s1.select(pl.col("entity_id").alias("s1")).join(per, on="s1", how="left").fill_null(0)
    d = per.with_columns((pl.col("n2") - pl.col("n3")).abs().alias("ad"))
    M["balance"] = {"S1": d.height, "absdiff_dist": dict(d.group_by("ad").len().sort("ad").head(8).iter_rows()),
                    "joint_top": d.group_by("n2", "n3").len().sort("len", descending=True).head(15).rows()}
    log("balance", json.dumps(M["balance"]))
    # 2. ties for empty-address true matches
    e = t.filter(pl.col("emp")).join(s1.select(pl.col("entity_id").alias("s1"), "country", pl.col("name_core").alias("nc1")), on="s1")
    s1c = s1.select(pl.col("entity_id").alias("c"), "country", pl.col("name_core").alias("nc_m"), pl.col("name_legal").alias("lg_c"))
    cand = e.select("m", "s1", "src", "nc_m", "lg_m", "country").join(s1c, on=["country", "nc_m"])     # same-name S1 of the record
    k = cand.group_by("m").len("k")
    cand = cand.join(k, on="m").filter(pl.col("k") >= 2)
    log("empty-address true records", e.height, "with same-name tie", cand["m"].n_unique())
    # other non-empty true matches of each candidate S1, by source
    oth = t.filter(~pl.col("emp")).group_by("s1").agg((pl.col("src") == 2).sum().cast(pl.Int64).alias("o2"), (pl.col("src") == 3).sum().cast(pl.Int64).alias("o3"))
    cand = cand.join(oth.rename({"s1": "c"}), on="c", how="left").fill_null(0).with_columns(
        pl.when(pl.col("src") == 2).then(pl.col("o2")).otherwise(pl.col("o3")).alias("same"),
        pl.when(pl.col("src") == 2).then(pl.col("o3")).otherwise(pl.col("o2")).alias("other"),
        (pl.col("c") == pl.col("s1")).alias("owner"),
        (pl.col("lg_c").fill_null("") == pl.col("lg_m").fill_null("")).alias("legal_eq"))
    cand = cand.with_columns((pl.col("other") - pl.col("same")).alias("deficit"), (pl.col("o2") + pl.col("o3")).alias("tot"))
    res = {}
    for name, score in [("R_src", -pl.col("same")), ("R_def", pl.col("deficit")), ("R_tot", -pl.col("tot")),
                        ("R_legal", pl.col("legal_eq").cast(pl.Int32)),
                        ("R_def_then_legal", pl.col("deficit") * 10 + pl.col("legal_eq").cast(pl.Int32))]:
        c = cand.with_columns(score.alias("sc"))
        c = c.with_columns(pl.col("sc").max().over("m").alias("mx"))
        top = c.filter(pl.col("sc") == pl.col("mx")).group_by("m").agg(pl.len().alias("ntop"), pl.col("owner").any().alias("hit"), pl.col("k").first())
        for lab, f in [("k2", pl.col("k") == 2), ("k3+", pl.col("k") >= 3)]:
            x = top.filter(f)
            uniq = x.filter(pl.col("ntop") == 1)
            res[f"{name}_{lab}"] = {"records": x.height, "unique_pick": uniq.height,
                                    "acc_unique": round(uniq["hit"].mean() or 0, 4), "chance": round(float((1 / x["k"]).mean() or 0), 4)}
        log(name, json.dumps({kk: v for kk, v in res.items() if kk.startswith(name)}))
    M["ties"] = res
    M["runtime_min"] = round((time.time() - T0) / 60, 1)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["error"] = traceback.format_exc(); log("ERROR", M["error"])
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
