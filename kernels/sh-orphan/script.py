"""sh-orphan: step 5 (France recall decomposition) + where the surplus test pool records come from. CPU, no labels.
For every test S2/S3 record, per country:
  claimed         : our best probe file assigns it to some test S1
  cand_hi / cand_lo: not claimed, but in some S1's candidate list; best candidate S1 is (not) name+address similar
                    (under-scored vs plausible decoy)
  no_cand         : in no candidate list (blocking miss, or its entity is not in test S1)
For no_cand records, a block search (house number + first name token, and first address word + first name token)
against test S1 and train S1 says whether a plausible parent exists anywhere.
Similarity: name token_set_ratio >= 90 and address token_sort_ratio >= 80 (normalised text).
Outputs: orphan.json, orphan_log.txt, metrics.json."""
import glob, json, subprocess, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/orphan_log.txt", "w")
OUT = {}
PROBE = "matching_results_dec_cebase_frv2_frce_fr93.tsv"
CANDS = "candidate_pairs_dec_frv2.tsv"
CAP = 400
CHUNK = 5_000_000


def log(*a):
    """Print to stdout and the log file, flushed."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def dump():
    """Write results collected so far."""
    json.dump(OUT, open(f"{W}/orphan.json", "w"), indent=1, default=str)


def find(name):
    """First path under /kaggle/input with basename `name`."""
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]


def read_src(path):
    """Read a source TSV as strings, quoting off."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0, missing_utf8_is_empty_string=False)


def read_lists(path, col):
    """Explode an id-list submission file into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def norm(col):
    """NFKD, drop marks, lowercase, non-alphanumerics -> space."""
    return (pl.col(col).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())


def prep(df):
    """Normalised name/address plus two block keys (house number or first address word, x first name token)."""
    df = df.with_columns(norm("business_name").alias("n"), norm("business_address").alias("a"))
    n1 = pl.col("n").str.extract(r"^(\S+)", 1).fill_null("")
    return df.with_columns(
        pl.concat_str([pl.col("a").str.extract(r"(\d+)", 1).fill_null("#"), n1], separator="|").alias("bk1"),
        pl.concat_str([pl.col("a").str.extract(r"(\p{L}\S*)", 1).fill_null("#"), n1], separator="|").alias("bk2"))


def sims(p, a="n", b="n2", c="a", d="a2"):
    """Name token_set_ratio and address token_sort_ratio for aligned pair columns, chunked."""
    from rapidfuzz import fuzz, process
    rn, ra = [], []
    for i in range(0, p.height, CHUNK):
        q = p.slice(i, CHUNK)
        rn.append(process.cpdist(q[a].to_list(), q[b].to_list(), scorer=fuzz.token_set_ratio, workers=-1))
        ra.append(process.cpdist(q[c].to_list(), q[d].to_list(), scorer=fuzz.token_sort_ratio, workers=-1))
    cat = lambda x: np.concatenate(x) if x else np.array([])
    return p.with_columns(pl.Series("rn", cat(rn), pl.Float64), pl.Series("ra", cat(ra), pl.Float64))


def best_parent(q, ref, label):
    """For records q (id, n, a, bk1, bk2) best name+address similarity to any ref record sharing a block key."""
    parts, info = [], {}
    for bk in ("bk1", "bk2"):
        ct = q.group_by(bk).len().rename({"len": "nq"}); cr = ref.group_by(bk).len().rename({"len": "nr"})
        kk = ct.join(cr, on=bk).filter(pl.col("nq") * pl.col("nr") <= CAP)
        p = (q.select("id", bk, "n", "a").join(kk.select(bk), on=bk)
             .join(ref.select(pl.col("id").alias("pid"), bk, pl.col("n").alias("n2"), pl.col("a").alias("a2")), on=bk))
        info[bk] = p.height
        parts.append(sims(p).select("id", "rn", "ra"))
    s = pl.concat(parts).with_columns((pl.col("rn") + pl.col("ra")).alias("sc")).sort("sc", descending=True).group_by("id").first()
    log(f"  best_parent {label}: pairs {info}, with any block partner {s.height}/{q.height}")
    return s.select("id", pl.col("rn").alias(f"rn_{label}"), pl.col("ra").alias(f"ra_{label}"))


def main():
    """Classify every test pool record; parent search for records in no candidate list."""
    t0 = time.time()
    subprocess.run("pip install -q -U 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    te1 = prep(read_src(find("test_source1.tsv")).rename({"entity_id": "id"}))
    tep = prep(pl.concat([read_src(find(f"test_source{k}.tsv")) for k in (2, 3)]).rename({"entity_id": "id"}))
    tr1 = prep(read_src(find("train_source1.tsv")).rename({"entity_id": "id"}))
    pred = read_lists(find(PROBE), "matched_entity_ids")
    cand = read_lists(find(CANDS), "candidate_entity_ids")
    log(f"loaded {time.time()-t0:.0f}s: pred {pred.height} cand pairs {cand.height}")
    # best candidate S1 similarity for each candidate record
    cp = (cand.join(te1.select(pl.col("id").alias("s1"), pl.col("n").alias("n2"), pl.col("a").alias("a2")), on="s1")
          .join(tep.select(pl.col("id").alias("m"), "n", "a"), on="m"))
    cp = sims(cp).with_columns((pl.col("rn") + pl.col("ra")).alias("sc"))
    bestc = cp.sort("sc", descending=True).group_by("m").agg(pl.col("rn").first().alias("rn_c"), pl.col("ra").first().alias("ra_c"),
                                                               pl.len().alias("n_cand_S1"))
    log(f"cand sims {time.time()-t0:.0f}s")
    claimed = pred.select(pl.col("m")).unique().with_columns(pl.lit(True).alias("claimed"))
    r = (tep.select(pl.col("id").alias("m"), "country").join(claimed, on="m", how="left").join(bestc, on="m", how="left")
         .with_columns(pl.col("claimed").fill_null(False)))
    hi = (pl.col("rn_c") >= 90) & (pl.col("ra_c") >= 80)
    r = r.with_columns(pl.when(pl.col("claimed")).then(pl.lit("claimed"))
                       .when(pl.col("n_cand_S1").is_null()).then(pl.lit("no_cand"))
                       .when(hi).then(pl.lit("cand_hi")).otherwise(pl.lit("cand_lo")).alias("cls"))
    n1 = dict(te1.group_by("country").len().rows())
    res = {}
    for c in sorted(r["country"].unique().to_list()):
        g = r.filter(pl.col("country") == c)
        vc = dict(g.group_by("cls").len().rows())
        res[c] = {"records": g.height, **{f"share_{k}": round(v / g.height, 4) for k, v in vc.items()},
                  **{f"{k}_per_S1": round(v / n1[c], 4) for k, v in vc.items()}}
    OUT["classes"] = res
    log("classes:", json.dumps(res, indent=1)); dump()
    # parent search for no_cand records (sample per country to bound cost) against test S1 and train S1
    nc = r.filter(pl.col("cls") == "no_cand").select("m", "country")
    samp = pl.concat([nc.filter(pl.col("country") == c).sample(min(200_000, nc.filter(pl.col("country") == c).height), seed=0)
                      for c in nc["country"].unique().to_list()])
    q = tep.join(samp.select(pl.col("m").alias("id")), on="id")
    bt = best_parent(q, te1, "testS1")
    btr = best_parent(q, tr1, "trainS1")
    z = samp.rename({"m": "id"}).join(bt, on="id", how="left").join(btr, on="id", how="left")
    pr = {}
    for c in sorted(z["country"].unique().to_list()):
        g = z.filter(pl.col("country") == c)
        ht = ((pl.col("rn_testS1") >= 90) & (pl.col("ra_testS1") >= 80)).fill_null(False)
        hr = ((pl.col("rn_trainS1") >= 90) & (pl.col("ra_trainS1") >= 80)).fill_null(False)
        g = g.with_columns(ht.alias("ht"), hr.alias("hr"))
        pr[c] = {"sampled": g.height, "parent_in_test_S1": round(float(g["ht"].mean()), 4),
                 "parent_in_train_S1": round(float(g["hr"].mean()), 4),
                 "parent_train_only": round(float((g["hr"] & ~g["ht"]).mean()), 4),
                 "no_parent_found": round(float((~g["hr"] & ~g["ht"]).mean()), 4),
                 "median_best_name_sim_test": g["rn_testS1"].median(), "median_best_name_sim_train": g["rn_trainS1"].median()}
    OUT["no_cand_parents"] = pr
    log("no_cand parents:", json.dumps(pr, indent=1)); dump()
    # same parent search for a sample of CLAIMED records as a calibration of the block search's recall
    cl = r.filter(pl.col("cls") == "claimed").select("m", "country").sample(100_000, seed=1)
    q = tep.join(cl.select(pl.col("m").alias("id")), on="id")
    z = cl.rename({"m": "id"}).join(best_parent(q, te1, "testS1"), on="id", how="left")
    OUT["block_search_recall_on_claimed"] = {c: round(float(((z.filter(pl.col("country") == c)["rn_testS1"] >= 90) &
                                                               (z.filter(pl.col("country") == c)["ra_testS1"] >= 80)).fill_null(False).mean()), 4)
                                             for c in sorted(z["country"].unique().to_list())}
    log("block-search recall on claimed:", OUT["block_search_recall_on_claimed"]); dump()
    json.dump({"runtime_s": round(time.time() - t0)}, open(f"{W}/metrics.json", "w"))
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
