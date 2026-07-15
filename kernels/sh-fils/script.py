"""sh-fils: (1) decisive check on the France word-swap records, (2) three probe files (NOT submitted).
(1) House-number change rate of CONFIDENT pairs (claimed by the best file AND stage-2 p >= 0.998, which bypasses the CE
    so blend = p) per country, overall and for pairs whose only name difference is one added word, per added word.
    (a) US/India noise suffixes as added words in France best pairs, per S1. (b) per-S1 rate of added
    fils/groupe/developpement/associes/cie in France vs US/India noise suffixes in US/India.
(2) P-DIAG : best file with every non-France row emptied (France rows unchanged) -> France-only diagnostic.
    P-FILS-A: best file + unclaimed France records whose best candidate S1 is X, same house number, exactly one added
              word in the French suffix set and NO S1 core word dropped (core intact).
    P-FILS-A2: like A but one S1 core word may be dropped (the dominant noise form), suffixes fils/groupe/
              developpement/associes only (cie/frs/services are already claimed).
    P-FILS-B: best file + unclaimed France records whose best candidate S1 is X, same house number, address sim >= 70,
              exactly one core word dropped and one added (the ~43k swap set).
    Exclusivity: a record is added only if no S1 claims it, and only to its single best candidate S1.
    Every file is checked with the official validate_submission.py (with candidate_pairs_dec_frv2.tsv).
Outputs: fils.json, fils_log.txt, metrics.json, diff_report.json, P_DIAG.tsv, P_FILS_A.tsv, P_FILS_B.tsv."""
import glob, json, os, subprocess, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/fils_log.txt", "w")
OUT = {}
PROBE = "matching_results_dec_cebase_frv2_frce_fr93.tsv"
CANDS = "candidate_pairs_dec_frv2.tsv"
CHUNK = 5_000_000
STOP = ["inc", "llc", "ltd", "corp", "corporation", "co", "company", "pvt", "private", "limited", "llp", "lp", "pc",
        "pa", "plc", "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "the", "and", "of", "et", "de", "des",
        "du", "la", "le", "les", "d", "l", "s", "a"]
FR_SUFFIX = ["fils", "groupe", "developpement", "associes", "cie", "compagnie", "freres", "frs"]
US_NOISE = ["center", "services", "service", "partners", "incorporated", "com", "lnc", "5ervices", "5ervice"]
FOCUS = FR_SUFFIX + US_NOISE + ["france", "club", "ecole", "centre", "federation"]


def log(*a):
    """Print to stdout and the log file, flushed."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def dump():
    """Write results so far."""
    json.dump(OUT, open(f"{W}/fils.json", "w"), indent=1, default=str)


def find(name, sub=""):
    """First path under /kaggle/input with basename `name` (optionally containing `sub`)."""
    hits = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if sub in h]
    return hits[0]


def read_src(path):
    """Read a source TSV as strings, quoting off."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0, missing_utf8_is_empty_string=False)


def read_lists(path, col):
    """Explode an id-list file into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def norm(col):
    """NFKD, drop marks, lowercase, non-alphanumerics -> space."""
    return (pl.col(col).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())


def prep(df):
    """Normalised text, core name tokens (legal forms / function words removed), first house number."""
    df = df.with_columns(norm("business_name").alias("n"), norm("business_address").alias("a"))
    return df.with_columns(
        pl.col("n").str.split(" ").list.eval(pl.element().filter(~pl.element().is_in(STOP) & (pl.element() != ""))).list.unique().alias("core"),
        pl.col("a").str.extract(r"(\d+)", 1).str.strip_chars_start("0").alias("hn"))


def pair_feats(p):
    """Address token_sort_ratio, dropped / added core words, house-number relation for aligned (S1 side = *2) pairs."""
    from rapidfuzz import fuzz, process
    ra, rn = [], []
    for i in range(0, p.height, CHUNK):
        q = p.slice(i, CHUNK)
        ra.append(process.cpdist(q["a"].to_list(), q["a2"].to_list(), scorer=fuzz.token_sort_ratio, workers=-1))
        rn.append(process.cpdist(q["n"].to_list(), q["n2"].to_list(), scorer=fuzz.token_set_ratio, workers=-1))
    cat = lambda x: np.concatenate(x) if x else np.array([])
    p = p.with_columns(pl.Series("ra", cat(ra), pl.Float64), pl.Series("rn", cat(rn), pl.Float64))
    return p.with_columns(
        pl.col("core2").list.set_difference(pl.col("core")).alias("dropped"),
        pl.col("core").list.set_difference(pl.col("core2")).alias("added"),
        pl.when(pl.col("hn").is_null() | pl.col("hn2").is_null()).then(pl.lit(None, pl.Boolean))
        .otherwise(pl.col("hn") == pl.col("hn2")).alias("same_hn")
    ).with_columns(pl.col("dropped").list.len().alias("nd"), pl.col("added").list.len().alias("na"),
                   pl.col("added").list.first().alias("aw"))


def write_file(path, s1_order, pairs):
    """Write a matching_results.tsv in the S1 order of the best file."""
    agg = pairs.group_by("s1").agg(pl.col("m").unique(maintain_order=True).str.join(",").alias("ids"))
    out = s1_order.join(agg, on="s1", how="left").with_columns(pl.col("ids").fill_null(""))
    with open(path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for a, b in out.select("s1", "ids").iter_rows():
            f.write(f"{a}\t{b}\n")


def diff(base, new, cty):
    """Per country: S1 rows changed, pairs added, pairs removed, S1 empty before/after."""
    res = {}
    kb = base.with_columns(pl.lit(1).alias("b")); kn = new.with_columns(pl.lit(1).alias("n"))
    j = kb.join(kn, on=["s1", "m"], how="full", coalesce=True).join(cty, on="s1", how="left")
    for c in sorted(cty["country"].unique().to_list()):
        g = j.filter(pl.col("country") == c)
        add = g.filter(pl.col("b").is_null()); rem = g.filter(pl.col("n").is_null())
        n1 = cty.filter(pl.col("country") == c).height
        nb = base.join(cty.filter(pl.col("country") == c), on="s1")["s1"].n_unique()
        nn = new.join(cty.filter(pl.col("country") == c), on="s1")["s1"].n_unique()
        res[c] = {"S1": n1, "S1_changed": pl.concat([add["s1"], rem["s1"]]).n_unique(), "pairs_added": add.height,
                  "pairs_removed": rem.height, "S1_nonempty_before": nb, "S1_nonempty_after": nn,
                  "empty_before": round(1 - nb / n1, 5), "empty_after": round(1 - nn / n1, 5)}
    return res


def main():
    """Check, then build and validate the three probe files."""
    t0 = time.time()
    subprocess.run("pip install -q -U 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    te1 = prep(read_src(find("test_source1.tsv")).rename({"entity_id": "id"}))
    tep = prep(pl.concat([read_src(find(f"test_source{k}.tsv")) for k in (2, 3)]).rename({"entity_id": "id"}))
    probe_raw = pl.read_csv(find(PROBE), separator="\t", quote_char=None, infer_schema_length=0)
    s1_order = probe_raw.select(pl.col("source1_entity_id").alias("s1"))
    pred = read_lists(find(PROBE), "matched_entity_ids")
    cand = read_lists(find(CANDS), "candidate_entity_ids")
    sc = pl.read_parquet(find("test_scores.parquet", "ber-dec-test3")).select("s1", "m", "p")
    log(f"loaded {time.time()-t0:.0f}s: pred {pred.height} cand {cand.height} scores {sc.height}")
    cty = te1.select(pl.col("id").alias("s1"), "country")
    n1 = dict(cty.group_by("country").len().rows())
    s1c = te1.select(pl.col("id").alias("s1"), pl.col("n").alias("n2"), pl.col("a").alias("a2"), pl.col("core").alias("core2"), pl.col("hn").alias("hn2"), "country")
    pc = tep.select(pl.col("id").alias("m"), "n", "a", "core", "hn")
    cp = pair_feats(cand.join(s1c, on="s1").join(pc, on="m"))
    cp = (cp.join(pred.with_columns(pl.lit(True).alias("claimed")), on=["s1", "m"], how="left")
          .join(sc, on=["s1", "m"], how="left").with_columns(pl.col("claimed").fill_null(False)))
    log(f"pairs {time.time()-t0:.0f}s: {cp.height}, with stage-2 score {cp['p'].is_not_null().sum()}")

    # ---------------- (1) house-number change rate of confident matches
    conf = cp.filter(pl.col("claimed") & (pl.col("p") >= 0.998) & pl.col("same_hn").is_not_null())
    r1 = {}
    for c in sorted(n1):
        g = conf.filter(pl.col("country") == c)
        one = g.filter((pl.col("nd") == 0) & (pl.col("na") == 1))
        r1[c] = {"confident_pairs_with_hn": g.height, "hn_changed_rate": round(1 - float(g["same_hn"].mean()), 4),
                 "only_one_added_word_pairs": one.height,
                 "only_one_added_word_hn_changed_rate": round(1 - float(one["same_hn"].mean()), 4) if one.height else None,
                 "no_name_change_pairs_hn_changed_rate": round(1 - float(g.filter((pl.col("nd") == 0) & (pl.col("na") == 0))["same_hn"].mean()), 4),
                 "by_added_word": {w: [x.height, round(1 - float(x["same_hn"].mean()), 4)] for w in FOCUS
                                   if (x := one.filter(pl.col("aw") == w)).height >= 20}}
    OUT["confident_hn_change"] = r1
    log("(1) confident pairs, house-number change:", json.dumps(r1, indent=1)); dump()
    # the swap records themselves: hn change rate in ALL France best pairs adding each focus word (any claim status)
    best = cp.with_columns((pl.col("rn") + pl.col("ra")).alias("sc")).sort("sc", descending=True).group_by("m").first()
    # (a)+(b) per-S1 rate of added words among best pairs (d0a1 and d1a1 separately), claimed share, hn change
    ab = {}
    for c in sorted(n1):
        g = best.filter((pl.col("country") == c) & (pl.col("na") == 1) & (pl.col("nd") <= 1))
        ab[c] = {}
        for w in FOCUS:
            x = g.filter(pl.col("aw") == w)
            if x.height == 0: continue
            x0, x1 = x.filter(pl.col("nd") == 0), x.filter(pl.col("nd") == 1)
            ab[c][w] = {"per_S1": round(x.height / n1[c], 5), "core_intact_per_S1": round(x0.height / n1[c], 5),
                        "one_dropped_per_S1": round(x1.height / n1[c], 5), "claimed": round(float(x["claimed"].mean()), 3),
                        "hn_changed": round(1 - float(x["same_hn"].drop_nulls().mean()), 4) if x["same_hn"].drop_nulls().len() else None}
    for c in sorted(n1):
        ab[c]["_sum_FR_SUFFIX_per_S1"] = round(sum(v["per_S1"] for w, v in ab[c].items() if w in FR_SUFFIX), 4)
        ab[c]["_sum_US_NOISE_per_S1"] = round(sum(v["per_S1"] for w, v in ab[c].items() if w in US_NOISE), 4)
    OUT["added_word_rates"] = ab
    log("(a)(b) added-word rates:", json.dumps(ab, indent=1)); dump()

    # ---------------- (2) probe files
    claimed_m = pred.select("m").unique()
    un = best.join(claimed_m, on="m", how="anti").filter((pl.col("country") == "France") & (pl.col("same_hn") == True))
    add_a = un.filter((pl.col("nd") == 0) & (pl.col("na") == 1) & pl.col("aw").is_in(FR_SUFFIX)).select("s1", "m")
    add_a2 = un.filter((pl.col("nd") <= 1) & (pl.col("na") == 1) & pl.col("aw").is_in(["fils", "groupe", "developpement", "associes"])).select("s1", "m")
    add_b = un.filter((pl.col("nd") == 1) & (pl.col("na") == 1) & (pl.col("ra") >= 70)).select("s1", "m")
    # A variant that allows one dropped word (the pattern seen in samples), reported only
    OUT["fils_A_if_one_drop_allowed"] = un.filter((pl.col("nd") <= 1) & (pl.col("na") == 1) & pl.col("aw").is_in(FR_SUFFIX)).height
    fr = cty.filter(pl.col("country") == "France").select("s1")
    files = {"P_DIAG": pred.join(fr, on="s1"),
             "P_FILS_A": pl.concat([pred, add_a]).unique(maintain_order=True),
             "P_FILS_A2": pl.concat([pred, add_a2]).unique(maintain_order=True),
             "P_FILS_B": pl.concat([pred, add_b]).unique(maintain_order=True)}
    val = find("validate_submission.py")
    tdir = os.path.dirname(find("test_source1.tsv"))
    cfile = find(CANDS)
    rep = {}
    for name, pairs in files.items():
        path = f"{W}/{name}.tsv"
        write_file(path, s1_order, pairs)
        rc = subprocess.run(f"python3 {val} --matching {path} --candidate {cfile} --test-dir {tdir}",
                            shell=True, capture_output=True, text=True)
        rep[name] = {"validator": "PASS" if rc.returncode == 0 else "FAIL", "validator_tail": rc.stdout[-600:],
                     "diff_vs_best": diff(pred, pairs, cty)}
        # added-pair composition for the FILS files
        if name != "P_DIAG":
            addp = {"P_FILS_A": add_a, "P_FILS_A2": add_a2, "P_FILS_B": add_b}[name].join(un.select("s1", "m", "aw", "dropped"), on=["s1", "m"])
            rep[name]["top_added_words"] = addp.group_by("aw").len().sort("len", descending=True).head(20).rows()
            rep[name]["S1_that_were_empty"] = int(addp.join(pred.select("s1").unique(), on="s1", how="anti")["s1"].n_unique())
        log(f"{name}: {rep[name]['validator']}", json.dumps(rep[name]["diff_vs_best"]))
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1, default=str)
    OUT["probes"] = rep; dump()
    json.dump({"runtime_s": round(time.time() - t0), "probe_base": PROBE}, open(f"{W}/metrics.json", "w"))
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
