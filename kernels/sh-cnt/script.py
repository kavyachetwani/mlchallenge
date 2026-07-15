"""sh-cnt: count test. If records that add word w (same house number, unclaimed) were MISSED MATCHES, the S1s
they attach to would show a claimed-count deficit vs other S1s; if decoys, no deficit. Calibrated on train (true k of S1
with vs without a decoy / with vs without each added word). Label-free on test. Built on sh-words:
sh-words: per ADDED name word, does the record keep its best S1's house number (noise) or shift it (decoy)?
Validated on train labels (share same house number vs P(match) per added word), then applied to test per country
with claimed share from our best probe. Label-free on test. Built on sh-frsig:
sh-frsig: structural P(match | pair shape) learned on TRAIN labels (US/India), applied to TEST pairs per country.
Shape = house-number relation (same / diff / missing) x address-similarity bucket x #name words dropped x #added
(after removing legal forms and function words; a small hand-written stop list, language-agnostic otherwise).
Train pairs: every pool record's best S1 among block partners (house number + longest address word; empty-address
records blocked on first name token), label from the ground truth.
Test pairs: every pool record's best S1 among its candidate lists (candidate_pairs_dec_frv2), split into claimed /
unclaimed by our best probe file.
Reports per country: expected true matches among UNCLAIMED pairs (missed recall) and mean P over CLAIMED pairs
(an estimate of precision), both via the train shape table. No test labels, no hand labels.
Outputs: cnt.json, cnt_log.txt, metrics.json."""
import glob, json, subprocess, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/cnt_log.txt", "w")
OUT = {}
PROBE = "matching_results_dec_cebase_frv2_frce_fr93.tsv"
CANDS = "candidate_pairs_dec_frv2.tsv"
CAP = 400
CHUNK = 5_000_000
STOP = ["inc", "llc", "ltd", "corp", "corporation", "co", "company", "pvt", "private", "limited", "llp", "lp", "pc",
        "pa", "plc", "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "the", "and", "of", "et", "de", "des",
        "du", "la", "le", "les", "d", "l", "s", "a"]


def log(*a):
    """Print to stdout and the log file, flushed."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def dump():
    """Write results so far."""
    json.dump(OUT, open(f"{W}/cnt.json", "w"), indent=1, default=str)


def find(name):
    """First path under /kaggle/input with basename `name`."""
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]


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
    """Normalised text, core name tokens, house number, block keys."""
    df = df.with_columns(norm("business_name").alias("n"), norm("business_address").alias("a"))
    words = pl.col("a").str.extract_all(r"\p{L}{4,}")
    return df.with_columns(
        pl.col("n").str.split(" ").list.eval(pl.element().filter(~pl.element().is_in(STOP) & (pl.element() != ""))).list.unique().alias("core"),
        pl.col("a").str.extract(r"(\d+)", 1).str.strip_chars_start("0").alias("hn"),
        (pl.col("a").str.extract(r"(\d+)", 1).str.strip_chars_start("0").fill_null("#") + "|" +
         words.list.eval(pl.element().filter(pl.element().str.len_chars() == pl.element().str.len_chars().max())).list.first().fill_null("#")).alias("bk"),
        ("E|" + pl.col("n").str.extract(r"^(\S+)", 1).fill_null("")).alias("bkn"))


def sims(p):
    """Name token_set_ratio (rn) and address token_sort_ratio (ra) for aligned columns n/n2, a/a2."""
    from rapidfuzz import fuzz, process
    rn, ra = [], []
    for i in range(0, p.height, CHUNK):
        q = p.slice(i, CHUNK)
        rn.append(process.cpdist(q["n"].to_list(), q["n2"].to_list(), scorer=fuzz.token_set_ratio, workers=-1))
        ra.append(process.cpdist(q["a"].to_list(), q["a2"].to_list(), scorer=fuzz.token_sort_ratio, workers=-1))
    cat = lambda x: np.concatenate(x) if x else np.array([])
    return p.with_columns(pl.Series("rn", cat(rn), pl.Float64), pl.Series("ra", cat(ra), pl.Float64))


def shape(p):
    """Add the structural shape key to aligned pairs (S1 side suffix 2)."""
    hn = (pl.when(pl.col("hn").is_null() | pl.col("hn2").is_null()).then(pl.lit("hnX"))
          .when(pl.col("hn") == pl.col("hn2")).then(pl.lit("hn=")).otherwise(pl.lit("hn!")))
    ab = (pl.when(pl.col("a") == "").then(pl.lit("aE")).when(pl.col("ra") >= 90).then(pl.lit("a90"))
          .when(pl.col("ra") >= 70).then(pl.lit("a70")).otherwise(pl.lit("a0")))
    d = pl.col("core2").list.set_difference(pl.col("core")).list.len().clip(0, 2)
    a = pl.col("core").list.set_difference(pl.col("core2")).list.len().clip(0, 2)
    return p.with_columns(pl.concat_str([hn, ab, pl.lit("d") + d.cast(pl.Utf8), pl.lit("a") + a.cast(pl.Utf8)],
                                        separator="|").alias("shape"))


def refine(p):
    """Split one-dropped/one-added pairs into typo (dropped~added, ratio >= 70) vs swap (unrelated words)."""
    from rapidfuzz import fuzz, process
    one = (pl.col("shape").str.contains(r"\|d1\|a1$"))
    p = p.with_columns(pl.col("core2").list.set_difference(pl.col("core")).list.first().alias("dw"),
                       pl.col("core").list.set_difference(pl.col("core2")).list.first().alias("aw"))
    sim = process.cpdist(p["dw"].fill_null("").to_list(), p["aw"].fill_null("").to_list(), scorer=fuzz.ratio, workers=-1)
    p = p.with_columns(pl.Series("wsim", sim, pl.Float64))
    return p.with_columns(pl.when(one & (pl.col("wsim") >= 70)).then(pl.col("shape") + "T")
                          .when(one).then(pl.col("shape") + "S").otherwise(pl.col("shape")).alias("shape"))


def best_per_record(p):
    """Keep each pool record's best S1 partner by name+address similarity."""
    return p.with_columns((pl.col("rn") + pl.col("ra")).alias("sc")).sort("sc", descending=True).group_by("m").first()


def main():
    """Train shape table, test application per country."""
    t0 = time.time()
    subprocess.run("pip install -q -U 'rapidfuzz>=3.6' 2>&1 | tail -1", shell=True)
    s1cols = lambda d: d.select(pl.col("id").alias("s1"), pl.col("n").alias("n2"), pl.col("a").alias("a2"),
                                pl.col("core").alias("core2"), pl.col("hn").alias("hn2"), "country", "bk", "bkn")
    pcols = lambda d: d.select(pl.col("id").alias("m"), "n", "a", "core", "hn", "bk", "bkn")
    # ---------------- train
    tr1 = prep(read_src(find("train_source1.tsv")).rename({"entity_id": "id"}))
    trp = prep(pl.concat([read_src(find(f"train_source{k}.tsv")) for k in (2, 3)]).rename({"entity_id": "id"}))
    gt = read_lists(find("train_ground_truth.tsv"), "matched_entity_ids").with_columns(pl.lit(1).alias("y"))
    A, B = s1cols(tr1), pcols(trp)
    tr_s1 = tr1.select(pl.col("id").alias("s1"), "country")
    parts = []
    for key, bsel in (("bk", B.filter(pl.col("a") != "")), ("bkn", B.filter(pl.col("a") == ""))):
        ca = A.group_by(key).len().rename({"len": "na"}); cb = bsel.group_by(key).len().rename({"len": "nb"})
        kk = ca.join(cb, on=key).filter(pl.col("na") * pl.col("nb") <= CAP).select(key)
        p = bsel.join(kk, on=key).join(A.drop([k for k in ("bk", "bkn") if k != key]), on=key)
        log(f"train pairs via {key}: {p.height}")
        parts.append(sims(p.drop(key)))
    trb = refine(shape(best_per_record(pl.concat(parts, how="diagonal_relaxed")))).join(gt, on=["s1", "m"], how="left").with_columns(pl.col("y").fill_null(0))
    # coverage: share of GT pairs that are some record's best block partner
    OUT["train_pairs"] = {"best_pairs": trb.height, "positives": int(trb["y"].sum()), "gt_pairs": gt.height}
    tab = trb.group_by("shape").agg(pl.len().alias("n"), pl.col("y").mean().alias("p")).sort("n", descending=True)
    # per-country agreement of the table (US vs India): generator invariance check at shape level
    tc = trb.group_by("shape", "country").agg(pl.col("y").mean().alias("p"), pl.len().alias("n")).pivot(on="country", index="shape", values=["p", "n"])
    OUT["train_shape_table"] = tab.head(80).rows()
    OUT["train_shape_US_vs_IN"] = tc.sort(tc.columns[-1], descending=True).head(60).rows()
    log(f"train {time.time()-t0:.0f}s:", json.dumps(OUT["train_pairs"]))
    for r in tab.head(40).rows(): log("  ", r)
    dump()
    del tr1, trp, A, B, parts
    # ---------------- test
    te1 = prep(read_src(find("test_source1.tsv")).rename({"entity_id": "id"}))
    tep = prep(pl.concat([read_src(find(f"test_source{k}.tsv")) for k in (2, 3)]).rename({"entity_id": "id"}))
    pred = read_lists(find(PROBE), "matched_entity_ids").with_columns(pl.lit(True).alias("claimed"))
    cand = read_lists(find(CANDS), "candidate_entity_ids")
    cp = sims(cand.join(s1cols(te1).drop("bk", "bkn"), on="s1").join(pcols(tep).drop("bk", "bkn"), on="m"))
    cp = refine(shape(cp)).join(pred, on=["s1", "m"], how="left").with_columns(pl.col("claimed").fill_null(False))
    ptab = tab.filter(pl.col("n") >= 200).select("shape", "p")
    n1 = dict(te1.group_by("country").len().rows())
    res = {}
    # claimed pairs: expected precision; unclaimed records (best candidate S1): expected missed matches
    cl = cp.filter(pl.col("claimed")).join(ptab, on="shape", how="left")
    claimed_recs = pred.select("m").unique()
    un = best_per_record(cp.join(claimed_recs, on="m", how="anti")).join(ptab, on="shape", how="left")
    for c in sorted(n1):
        g, h = cl.filter(pl.col("country") == c), un.filter(pl.col("country") == c)
        res[c] = {"claimed_per_S1": g.height / n1[c], "claimed_mean_trainP": g["p"].mean(),
                  "claimed_shape_coverage": float(g["p"].is_not_null().mean()),
                  "claimed_expected_FP_per_S1": float((1 - g["p"].fill_null(0.5)).sum()) / n1[c],
                  "unclaimed_best_per_S1": h.height / n1[c],
                  "unclaimed_expected_TP_per_S1": float(h["p"].fill_null(0).sum()) / n1[c],
                  "unclaimed_p_ge_0.8_per_S1": float((h["p"] >= 0.8).sum()) / n1[c],
                  "unclaimed_p_ge_0.8_expected_TP_per_S1": float(h.filter(pl.col("p") >= 0.8)["p"].sum()) / n1[c]}
        top = (h.group_by("shape").agg(pl.len().alias("n"), pl.col("p").first()).with_columns((pl.col("n") * pl.col("p")).alias("expTP"))
               .sort("expTP", descending=True, nulls_last=True).head(12))
        res[c]["unclaimed_top_shapes"] = top.rows()
        topc = (g.group_by("shape").agg(pl.len().alias("n"), pl.col("p").first()).with_columns((pl.col("n") * (1 - pl.col("p"))).alias("expFP"))
                .sort("expFP", descending=True, nulls_last=True).head(12))
        res[c]["claimed_top_FP_shapes"] = topc.rows()
    OUT["test"] = res
    # ---------------- count test
    WORDS = ["fils", "groupe", "developpement", "associes", "france", "club", "ecole", "amicale", "comite", "amis",
             "parents", "union", "centre", "compagnie", "federation", "service", "services", "cie", "frs",
             "enterprises", "business", "foundation", "partners", "center", "group", "holdings", "industries", "public"]
    def addw(d):
        """Single added core word (if exactly one) for best pairs."""
        return d.with_columns(pl.when(pl.col("core").list.set_difference(pl.col("core2")).list.len() == 1)
                              .then(pl.col("core").list.set_difference(pl.col("core2")).list.first()).alias("aw1"))
    # train: true k per S1; for S1s that are the best partner of an UNMATCHED record adding word w -> mean true k
    ktrue = gt.group_by("s1").len().rename({"len": "k"})
    s1c = tr_s1.join(ktrue, on="s1", how="left").with_columns(pl.col("k").fill_null(0))
    t = addw(trb)
    base_tr = {c: float(s1c.filter(pl.col("country") == c)["k"].mean()) for c in ("US", "India")}
    trres = {"base_mean_k": base_tr, "by_word": {}}
    for w in WORDS:
        for lab, cond in (("decoy", pl.col("y") == 0), ("match", pl.col("y") == 1)):
            ids = t.filter((pl.col("aw1") == w) & cond).select("s1", "country").unique()
            if ids.height < 100: continue
            z = ids.join(s1c.select("s1", "k"), on="s1")
            trres["by_word"][f"{w}/{lab}"] = {c: [z.filter(pl.col("country") == c).height,
                                                   z.filter(pl.col("country") == c)["k"].mean()] for c in ("US", "India")}
    # all train S1 with ANY decoy best-paired vs none
    dec_s1 = t.filter(pl.col("y") == 0).select("s1").unique().with_columns(pl.lit(True).alias("hasdec"))
    z = s1c.join(dec_s1, on="s1", how="left").with_columns(pl.col("hasdec").fill_null(False))
    trres["any_decoy_vs_none"] = z.group_by("country", "hasdec").agg(pl.col("k").mean(), pl.len()).sort("country", "hasdec").rows()
    OUT["train_count"] = trres
    log("train count:", json.dumps(trres, indent=1, default=str)); dump()
    # test: claimed count per S1; S1s that are best partner of an UNCLAIMED record adding w (same hn)
    kcl = pred.group_by("s1").len().rename({"len": "kc"})
    t1c = te1.select(pl.col("id").alias("s1"), "country").join(kcl, on="s1", how="left").with_columns(pl.col("kc").fill_null(0))
    allb = addw(best_per_record(cp))
    teres = {"base_mean_claimed": {c: float(t1c.filter(pl.col("country") == c)["kc"].mean()) for c in sorted(n1)}, "by_word": {}}
    for w in WORDS:
        for lab, cond in (("unclaimed", ~pl.col("claimed")), ("claimed", pl.col("claimed"))):
            ids = allb.filter((pl.col("aw1") == w) & cond & (pl.col("hn") == pl.col("hn2"))).select("s1").unique()
            z = ids.join(t1c, on="s1")
            teres["by_word"][f"{w}/{lab}"] = {c: [z.filter(pl.col("country") == c).height, z.filter(pl.col("country") == c)["kc"].mean()]
                                              for c in sorted(n1) if z.filter(pl.col("country") == c).height >= 100}
    OUT["test_count"] = teres
    log("test count:", json.dumps(teres, indent=1, default=str)); dump()
    json.dump({"runtime_s": round(time.time() - t0)}, open(f"{W}/metrics.json", "w"))
    log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
