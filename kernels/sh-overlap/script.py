"""sh-overlap: train<->test entity overlap ("training-set entity lookup"), CPU only, no test labels.
A  test S1 vs train S1: exact (sorted-token normalised name+address) and near-duplicate twins, per country.
B  test S2/S3 pool vs train S2/S3 pool: exact / near twins; is the twin a train MATCH (of which S1) or a DECOY.
C  parent check: test pool records whose twin matches train S1 X; is X in test (via A); does our best probe
   assign the record consistently; records owned by an out-of-test entity that the probe assigns to a test S1.
D  label transfer: for test S1 with a train twin, transferred set vs predicted set.
E  LB-impact upper bounds for (i) dropping out-of-test-entity pairs and (ii) using transferred sets.
Near-duplicate tiers (within a block of house number + first name token, capped block size):
  strict: fuzz.ratio on sorted-token name >= 95 AND on sorted-token address >= 95
  loose : token_set_ratio(name) >= 95 AND ratio(sorted address) >= 90   (token_set tolerates an ADDED word,
          which is exactly the generator's decoy pattern, so loose is reported but not trusted)
Outputs: overlap.json, overlap_log.txt, metrics.json, s1_twins.parquet, pool_twins.parquet."""
import glob, json, subprocess, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/overlap_log.txt", "w")
OUT = {}
PROBE = "matching_results_dec_cebase_frv2_frce_fr93.tsv"
CAP = 400          # max train x test records per block for near-duplicate search
CHUNK = 5_000_000  # pairs per rapidfuzz batch


def log(*a):
    """Print to stdout and the log file, flushed."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def dump():
    """Write the results collected so far (called after every item so partial results survive)."""
    json.dump(OUT, open(f"{W}/overlap.json", "w"), indent=1, default=str)


def find(name):
    """Return the first path under /kaggle/input with basename `name`."""
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]


def read_src(path):
    """Read a source TSV as strings, quoting off."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0,
                       missing_utf8_is_empty_string=False)


def norm(col):
    """Vectorised normalisation: NFKD, drop combining marks, lowercase, non-alphanumerics -> space."""
    return (pl.col(col).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())


def prep(df):
    """Add sorted-token name/address keys (order-invariant) and the near-duplicate block key."""
    df = df.with_columns(norm("business_name").alias("n"), norm("business_address").alias("a"))
    srt = lambda c: pl.col(c).str.split(" ").list.sort().list.join(" ")
    df = df.with_columns(srt("n").alias("ns"), srt("a").alias("as"),
                         pl.col("a").str.extract(r"(\d+)", 1).alias("hn"),
                         pl.col("a").str.extract(r"(\p{L}\S*)", 1).alias("a1"),
                         pl.col("n").str.extract(r"^(\S+)", 1).fill_null("").alias("n1"))
    return df.with_columns(pl.concat_str([pl.coalesce(pl.col("hn"), pl.lit("#") + pl.col("a1").fill_null("")),
                                          pl.col("n1")], separator="|").alias("bk")).drop("n", "a", "a1", "n1")


def twins(te, tr, label):
    """Best train twin per test record: exact on (ns, as), else near-duplicate within blocks.
    te/tr need columns id, ns, as, bk. Returns frame (id, tid, tier, rn, ra, rs)."""
    from rapidfuzz import fuzz, process
    t0 = time.time()
    ex = (te.select("id", "ns", "as").join(tr.select(pl.col("id").alias("tid"), "ns", "as"), on=["ns", "as"])
          .group_by("id").agg(pl.col("tid").first(), pl.len().alias("n_exact_twins"))
          .with_columns(pl.lit("exact").alias("tier"), pl.lit(100.0).alias("rn"), pl.lit(100.0).alias("ra"),
                        pl.lit(100.0).alias("rs")))
    rest = te.join(ex.select("id"), on="id", how="anti")
    ct = rest.group_by("bk").len().rename({"len": "nte"})
    cr = tr.group_by("bk").len().rename({"len": "ntr"})
    k = ct.join(cr, on="bk")
    kk = k.filter(pl.col("nte") * pl.col("ntr") <= CAP)
    info = {"n_test": te.height, "exact": ex.height, "rest": rest.height,
            "rest_in_shared_block": int(k["nte"].sum()), "rest_in_capped_out_block": int(k["nte"].sum() - kk["nte"].sum()),
            "near_pairs": int((kk["nte"] * kk["ntr"]).sum())}
    p = (rest.select("id", "bk", "ns", "as").join(kk.select("bk"), on="bk")
         .join(tr.select(pl.col("id").alias("tid"), "bk", pl.col("ns").alias("ns2"), pl.col("as").alias("as2")), on="bk"))
    parts = []
    for i in range(0, p.height, CHUNK):
        q = p.slice(i, CHUNK)
        rn = process.cpdist(q["ns"].to_list(), q["ns2"].to_list(), scorer=fuzz.ratio, workers=-1)
        ra = process.cpdist(q["as"].to_list(), q["as2"].to_list(), scorer=fuzz.ratio, workers=-1)
        rs = process.cpdist(q["ns"].to_list(), q["ns2"].to_list(), scorer=fuzz.token_set_ratio, workers=-1)
        q = q.select("id", "tid").with_columns(pl.Series("rn", rn, pl.Float64), pl.Series("ra", ra, pl.Float64),
                                               pl.Series("rs", rs, pl.Float64))
        q = q.filter(((pl.col("rn") >= 95) & (pl.col("ra") >= 95)) | ((pl.col("rs") >= 95) & (pl.col("ra") >= 90)))
        parts.append(q)
    nr = pl.concat(parts) if parts else pl.DataFrame(schema={"id": pl.Utf8, "tid": pl.Utf8, "rn": pl.Float64,
                                                             "ra": pl.Float64, "rs": pl.Float64})
    nr = (nr.with_columns(pl.when((pl.col("rn") >= 95) & (pl.col("ra") >= 95)).then(pl.lit("strict"))
                          .otherwise(pl.lit("loose")).alias("tier"), (pl.col("rn") + pl.col("ra")).alias("sc"))
          .sort("sc", descending=True).group_by("id").agg(pl.all().first(), pl.len().alias("n_near_twins")).drop("sc"))
    info.update({"strict": int((nr["tier"] == "strict").sum()), "loose": int((nr["tier"] == "loose").sum()),
                 "secs": round(time.time() - t0)})
    log(f"  twins {label}: {json.dumps(info)}")
    out = pl.concat([ex.select("id", "tid", "tier", "rn", "ra", "rs"), nr.select("id", "tid", "tier", "rn", "ra", "rs")])
    return out, info


def f_beta(truth, pred, beta=0.5):
    """Per-entity organiser metric (empty/empty = 1)."""
    if not truth and not pred: return 1.0
    if not truth or not pred: return 0.0
    tp = len(truth & pred)
    if tp == 0: return 0.0
    p, r = tp / len(pred), tp / len(truth); b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def by_country(df, flag_cols, cty="country"):
    """Share of rows with each boolean flag, per country (and overall)."""
    res = {}
    for c, g in [("ALL", df)] + [(c, df.filter(pl.col(cty) == c)) for c in df[cty].unique().sort().to_list()]:
        res[c] = {"n": g.height, **{f: round(float(g[f].mean()), 5) for f in flag_cols}}
    return res


def main():
    """Run A-E, dumping results after every item."""
    t0 = time.time()
    subprocess.run("pip install -q -U 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    tr1, tr2, tr3 = (read_src(find(f"train_source{k}.tsv")) for k in (1, 2, 3))
    te1, te2, te3 = (read_src(find(f"test_source{k}.tsv")) for k in (1, 2, 3))
    gt = pl.read_csv(find("train_ground_truth.tsv"), separator="\t", quote_char=None, infer_schema_length=0)
    gtp = (gt.select(pl.col("source1_entity_id").alias("X"), pl.col("matched_entity_ids").str.split(",").alias("m"))
           .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    pr = pl.read_csv(find(PROBE), separator="\t", quote_char=None, infer_schema_length=0)
    pred = (pr.select(pl.col("source1_entity_id").alias("T"), pl.col("matched_entity_ids").str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    log(f"loaded {time.time()-t0:.0f}s; gt pairs {gtp.height}; probe {PROBE} pairs {pred.height}")
    rn = lambda d: d.rename({"entity_id": "id"})
    tr1, te1 = prep(rn(tr1)), prep(rn(te1))
    trp = prep(rn(pl.concat([tr2, tr3])))
    tep = prep(rn(pl.concat([te2, te3])))
    log(f"normalised {time.time()-t0:.0f}s: train S1 {tr1.height} pool {trp.height} | test S1 {te1.height} pool {tep.height}")

    # ---------------- A
    log("\n==== A: test S1 vs train S1 ====")
    s1t, info = twins(te1, tr1, "S1")
    s1t = s1t.rename({"id": "T", "tid": "X"})
    a = te1.select(pl.col("id").alias("T"), "country").join(s1t, on="T", how="left").with_columns(
        (pl.col("tier") == "exact").fill_null(False).alias("exact"),
        (pl.col("tier") == "strict").fill_null(False).alias("strict"),
        (pl.col("tier") == "loose").fill_null(False).alias("loose"),
        pl.col("tier").is_in(["exact", "strict"]).fill_null(False).alias("exact_or_strict"))
    OUT["A"] = {"info": info, "by_country": by_country(a, ["exact", "strict", "loose", "exact_or_strict"])}
    # country agreement of twins
    xc = a.filter(pl.col("X").is_not_null()).join(tr1.select(pl.col("id").alias("X"), pl.col("country").alias("cX")), on="X")
    OUT["A"]["twin_country_agree"] = float((xc["country"] == xc["cX"]).mean()) if xc.height else None
    log("A:", json.dumps(OUT["A"], indent=1)); dump()
    s1t.write_parquet(f"{W}/s1_twins.parquet")

    # ---------------- B
    log("\n==== B: test pool vs train pool ====")
    pt, info = twins(tep, trp, "pool")
    owner = gtp.group_by("m").agg(pl.col("X").first(), pl.len().alias("n_owners")).rename({"m": "tid"})
    pt = pt.rename({"id": "r"}).join(owner, on="tid", how="left")
    b = tep.select(pl.col("id").alias("r"), "country").join(pt, on="r", how="left").with_columns(
        pl.col("tier").is_in(["exact", "strict"]).fill_null(False).alias("twin_es"),
        (pl.col("tier").is_in(["exact", "strict"]) & pl.col("X").is_not_null()).fill_null(False).alias("twin_is_match"),
        (pl.col("tier").is_in(["exact", "strict"]) & pl.col("X").is_null()).fill_null(False).alias("twin_is_decoy"),
        (pl.col("tier") == "loose").fill_null(False).alias("loose"),
        (pl.col("r").str.slice(0, 2) == pl.col("tid").str.slice(0, 2)).fill_null(False).alias("same_source"))
    OUT["B"] = {"info": info, "by_country": by_country(b, ["twin_es", "twin_is_match", "twin_is_decoy", "loose", "same_source"])}
    log("B:", json.dumps(OUT["B"], indent=1)); dump()
    pt.write_parquet(f"{W}/pool_twins.parquet")

    # ---------------- C
    log("\n==== C: parent check ====")
    es = pl.col("tier").is_in(["exact", "strict"])
    X2T = s1t.filter(es).group_by("X").agg(pl.col("T").first().alias("T_of_X"))
    rX = pt.filter(es & pl.col("X").is_not_null()).select("r", "X").join(X2T, on="X", how="left")
    pown = pred.group_by("m").agg(pl.col("T").alias("pred_T")).rename({"m": "r"})
    c = rX.join(pown, on="r", how="left").join(tep.select(pl.col("id").alias("r"), "country"), on="r")
    c = c.with_columns(pl.col("T_of_X").is_not_null().alias("X_in_test"),
                       pl.col("pred_T").list.len().fill_null(0).alias("n_pred"),
                       pl.col("pred_T").list.contains(pl.col("T_of_X")).fill_null(False).alias("assigned_to_twin"))
    res = {}
    for cty, g in [("ALL", c)] + [(k, c.filter(pl.col("country") == k)) for k in c["country"].unique().sort().to_list()]:
        gi, go = g.filter(pl.col("X_in_test")), g.filter(~pl.col("X_in_test"))
        res[cty] = {"records_twin_of_train_match": g.height,
                    "X_in_test": gi.height,
                    "X_in_test_assigned_to_twin": int(gi["assigned_to_twin"].sum()),
                    "X_in_test_assigned_elsewhere": int(((gi["n_pred"] > 0) & ~gi["assigned_to_twin"]).sum()),
                    "X_in_test_unassigned": int((gi["n_pred"] == 0).sum()),
                    "X_out_of_test": go.height,
                    "X_out_of_test_assigned_to_some_test_S1": int((go["n_pred"] > 0).sum())}
    OUT["C"] = res
    log("C:", json.dumps(res, indent=1)); dump()

    # ---------------- D + E
    log("\n==== D/E: label transfer ====")
    # transferred set of X = test pool records whose (exact/strict) twin is a GT match of X
    trans = rX.group_by("X").agg(pl.col("r").alias("trans"))
    gsize = gtp.group_by("X").len().rename({"len": "gt_k"})
    ps = pred.group_by("T").agg(pl.col("m").alias("pred"))
    d = (s1t.filter(es).join(te1.select(pl.col("id").alias("T"), "country"), on="T")
         .join(trans, on="X", how="left").join(gsize, on="X", how="left").join(ps, on="T", how="left"))
    rows = d.select("T", "country", "trans", "gt_k", "pred").rows()
    n_by = te1.group_by("country").len().rows()
    ncty = dict(n_by); ntot = te1.height
    agg = {}
    for T, cty, tr_, gk, pd_ in rows:
        tset, pset = set(tr_ or []), set(pd_ or [])
        full = (gk or 0) == len(tset)   # every GT match of X has a test twin (singleton X counts as full)
        f = f_beta(tset, pset)
        for key in ("ALL", cty):
            z = agg.setdefault(key, {"S1_with_twin": 0, "full_coverage": 0, "agree_exact": 0, "change": 0,
                                     "sum_gain_if_transfer_true": 0.0, "sum_gain_full_only": 0.0})
            z["S1_with_twin"] += 1; z["full_coverage"] += full
            z["agree_exact"] += (tset == pset); z["change"] += (tset != pset)
            z["sum_gain_if_transfer_true"] += 1 - f
            if full: z["sum_gain_full_only"] += 1 - f
    for key, z in agg.items():
        n = ntot if key == "ALL" else ncty.get(key, 1)
        z["share_of_country_S1"] = z["S1_with_twin"] / n
        z["LB_delta_upper_(ii)"] = z["sum_gain_if_transfer_true"] / n
        z["LB_delta_upper_(ii)_full_only"] = z["sum_gain_full_only"] / n
        z["LB_delta_on_total_(ii)"] = z["sum_gain_if_transfer_true"] / ntot
    OUT["D"] = agg
    log("D:", json.dumps(agg, indent=1)); dump()
    # E (i): drop predicted pairs whose record belongs to an out-of-test entity; upper bound treats them as FPs
    bad = c.filter(~pl.col("X_in_test") & (pl.col("n_pred") > 0)).select("r").unique()
    pb = pred.join(bad.rename({"r": "m"}).with_columns(pl.lit(True).alias("bad")), on="m", how="left")
    g = pb.group_by("T").agg(pl.len().alias("k"), pl.col("bad").fill_null(False).sum().alias("kb")).filter(pl.col("kb") > 0)
    g = g.join(te1.select(pl.col("id").alias("T"), "country"), on="T")
    e = {}
    for cty, h in [("ALL", g)] + [(k, g.filter(pl.col("country") == k)) for k in g["country"].unique().sort().to_list()]:
        gain = 0.0
        for k, kb in h.select("k", "kb").rows():
            rem = k - kb   # assume the remaining predictions are all correct and complete
            gain += 1.0 - (0.0 if rem == 0 else f_beta(set(range(rem)), set(range(k))))
        e[cty] = {"S1_affected": h.height, "pairs_removed": int(h["kb"].sum()),
                  "S1_becoming_empty": int((h["k"] == h["kb"]).sum()), "LB_delta_upper_(i)_on_total": gain / ntot}
    OUT["E_i"] = e
    log("E(i):", json.dumps(e, indent=1)); dump()
    json.dump({"runtime_s": round(time.time() - t0), "probe": PROBE}, open(f"{W}/metrics.json", "w"))
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
