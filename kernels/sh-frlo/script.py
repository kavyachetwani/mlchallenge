"""sh-frlo: breakdown of unclaimed low-similarity candidates per country (is the France excess name- or address-driven?) plus 25 sample pairs per country for rule discovery. No labels.
Derived from sh-orphan: step 5 (France recall decomposition) + where the surplus test pool records come from. CPU, no labels.
For every test S2/S3 record, per country:
  claimed         : our best probe file assigns it to some test S1
  cand_hi / cand_lo: not claimed, but in some S1's candidate list; best candidate S1 is (not) name+address similar
                    (under-scored vs plausible decoy)
  no_cand         : in no candidate list (blocking miss, or its entity is not in test S1)
For no_cand records, a block search (house number + first name token, and first address word + first name token)
against test S1 and train S1 says whether a plausible parent exists anywhere.
Similarity: name token_set_ratio >= 90 and address token_sort_ratio >= 80 (normalised text).
Outputs: frlo.json, frlo_log.txt, metrics.json."""
import glob, json, subprocess, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/frlo_log.txt", "w")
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
    json.dump(OUT, open(f"{W}/frlo.json", "w"), indent=1, default=str)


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
    """Per country: unclaimed candidate records' best-S1 name/address similarity histograms, stage split, samples."""
    t0 = time.time()
    subprocess.run("pip install -q -U 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    raw1 = read_src(find("test_source1.tsv")).rename({"entity_id": "id"})
    rawp = pl.concat([read_src(find(f"test_source{k}.tsv")) for k in (2, 3)]).rename({"entity_id": "id"})
    te1, tep = prep(raw1), prep(rawp)
    pred = read_lists(find(PROBE), "matched_entity_ids")
    cand = read_lists(find(CANDS), "candidate_entity_ids")
    cp = (cand.join(te1.select(pl.col("id").alias("s1"), pl.col("n").alias("n2"), pl.col("a").alias("a2"), "country"), on="s1")
          .join(tep.select(pl.col("id").alias("m"), "n", "a"), on="m"))
    cp = sims(cp).with_columns((pl.col("rn") + pl.col("ra")).alias("sc"))
    claimed = pred.select("m").unique().with_columns(pl.lit(True).alias("claimed"))
    # best candidate S1 per record; keep unclaimed, low-similarity ones
    b = (cp.sort("sc", descending=True).group_by("m").first().join(claimed, on="m", how="left")
         .with_columns(pl.col("claimed").fill_null(False)))
    # the same statistics for CLAIMED pairs (reference of what accepted matches look like)
    cl = cp.join(pred.rename({"s1": "s1"}), on=["s1", "m"])
    lo = b.filter(~pl.col("claimed") & ~((pl.col("rn") >= 90) & (pl.col("ra") >= 80)))
    n1 = dict(te1.group_by("country").len().rows())
    res = {}
    for c in sorted(n1):
        g = lo.filter(pl.col("country") == c); h = cl.filter(pl.col("country") == c)
        cut = lambda x, e: np.histogram(x.to_numpy(), bins=e)[0].tolist()
        edges = [0, 50, 60, 70, 80, 90, 95, 101]
        res[c] = {"lo_per_S1": g.height / n1[c],
                  "lo_name_ge90_addr_lt80_per_S1": g.filter((pl.col("rn") >= 90)).height / n1[c],
                  "lo_name_lt90_addr_ge80_per_S1": g.filter((pl.col("rn") < 90) & (pl.col("ra") >= 80)).height / n1[c],
                  "lo_both_low_per_S1": g.filter((pl.col("rn") < 90) & (pl.col("ra") < 80)).height / n1[c],
                  "lo_hist_name": cut(g["rn"], edges), "lo_hist_addr": cut(g["ra"], edges),
                  "claimed_hist_name": cut(h["rn"], edges), "claimed_hist_addr": cut(h["ra"], edges),
                  "claimed_share_name_lt90": float((h["rn"] < 90).mean()), "claimed_share_addr_lt80": float((h["ra"] < 80).mean()),
                  "edges": edges}
    OUT["breakdown"] = res
    log("breakdown:", json.dumps(res, indent=1)); dump()
    # 25 raw sample pairs per country per sub-class for rule discovery (not labelled)
    rn1 = raw1.select(pl.col("id").alias("s1"), pl.col("business_name").alias("S1_name"), pl.col("business_address").alias("S1_addr"))
    rnp = rawp.select(pl.col("id").alias("m"), pl.col("business_name").alias("R_name"), pl.col("business_address").alias("R_addr"))
    samples = {}
    for c in sorted(n1):
        for sub, f in (("addr_ok_name_low", (pl.col("rn") < 90) & (pl.col("ra") >= 80)),
                       ("name_ok_addr_low", pl.col("rn") >= 90), ("both_low", (pl.col("rn") < 90) & (pl.col("ra") < 80))):
            g = lo.filter((pl.col("country") == c) & f)
            g = g.sample(min(25, g.height), seed=0).join(rn1, on="s1").join(rnp, on="m")
            samples[f"{c}/{sub}"] = g.select("rn", "ra", "S1_name", "R_name", "S1_addr", "R_addr").rows()
            log(f"\n--- {c} / {sub}")
            for r in samples[f"{c}/{sub}"]:
                log(f"  n{r[0]:.0f} a{r[1]:.0f} | {r[2]} || {r[3]} | {r[4]} || {r[5]}")
    OUT["samples"] = samples; dump()
    json.dump({"runtime_s": round(time.time() - t0)}, open(f"{W}/metrics.json", "w"))
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
