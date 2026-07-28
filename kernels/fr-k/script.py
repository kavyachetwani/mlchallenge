"""fr-k (CPU): rule K - add the best missing match to France S1s predicted with k <= 2 matches. France only.

Base = matching_results_avg_ce4_v6_kv.tsv (LB 0.989052). v7_kv_fr = v6 + the v5 France bundle (not submitted).
1. France proxy blend = sigmoid(0.6 logit p + 0.4 logit ce_fr): p from ber-dec-test3 (fr_test_scores if present, else
   test_scores), French CE from ber-ce-fr-train ce_test.parquet overridden by ber-france-v2 ce_test_france_new.parquet.
   Agreement with the base file's France claims at thr 0.87 (+ exclusivity) is reported (target >= 99.9%).
2. Rule K (France): S1 with k <= 2 base matches; its best candidate (base candidate file) that is unclaimed in the base,
   whose proxy best S1 is this S1, with blend in [0.55, 0.87), passing the France match profile:
   house number equal or missing on either side; no legal form added / swapped; not an in-place category swap (DP
   vocabulary); no decoy word (centre/compagnie/federation/service) added with a changed number; not a same-name record on
   a different street. At most 1 add per S1, each record at most once.
3. Gate: the same rule on US/India clean validation (dec-train val_scores + ber-ce-base2 CE, w 0.6, thr 0.75 proxy that
   reproduces 0.98942), house number change allowed (relaxed only there). Precision of the adds + F0.5 delta.
   GATE = precision >= 0.80 (plus the 40 printed France examples, judged by hand).
4. France k-distribution before/after vs the train truth distribution.
5. Files (always built, the gate decides use): K_only.tsv (v6 + K), K_plus_v5.tsv (v7 + K adds whose record v7 leaves
   unclaimed); US/India rows byte-identical to v6; validator --check-ids with the v6 candidate file; diff_report.json.
Writes progress.log, metrics.json (always), examples_fr.md, diff_report.json.
"""
import glob, json, os, random, subprocess, time, traceback

import numpy as np
import polars as pl
try:
    from rapidfuzz import fuzz
except ImportError:                                   # not on the Kaggle image
    subprocess.run("pip install -q rapidfuzz", shell=True)
    from rapidfuzz import fuzz

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "mode": "PROXY"}
EPS = 1e-6
W_BLEND, LO = 0.6, 0.55
THR_FR, THR_VAL = 0.87, 0.75
# v7_kv_fr moved to an earlier dataset version; v8 = v6 + family adds (US/India only) + the same France bundle, so v8's
# France rows are v7's France rows. US/India rows always come from v6.
BASE, V7 = "matching_results_avg_ce4_v6_kv.tsv", "matching_results_avg_ce4_v8_kv_fam_fr.tsv"
CANDS = "candidate_pairs_avg_ce4_v6_kv.tsv"
STOP = ["inc", "llc", "ltd", "corp", "corporation", "co", "company", "pvt", "private", "limited", "llp", "lp", "pc", "pa", "plc",
        "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "the", "and", "of", "et", "de", "des", "du", "la", "le", "les", "d", "l", "s", "a"]
LEGAL = ["sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "inc", "llc", "ltd", "corp", "corporation", "co", "company",
         "pvt", "private", "limited", "llp", "lp", "pc", "pa", "plc"]
SUF_FR = ["fils", "groupe", "developpement", "associes", "france", "services", "cie"]
SUF_USIN = ["center", "services", "service", "partners", "incorporated"]
DECOY = ["centre", "compagnie", "federation", "service"]
STREET_TYPE = ["rue", "r", "avenue", "av", "ave", "bd", "boulevard", "blvd", "place", "pl", "allee", "all", "ale", "impasse", "imp", "chemin",
               "ch", "che", "route", "rte", "cours", "crs", "square", "sq", "quai", "qu", "passage", "pass", "cite", "residence", "res", "voie",
               "sentier", "esplanade", "parvis", "promenade", "rond", "point", "hameau", "lieu", "dit", "no", "n", "numero", "de", "du", "des",
               "la", "le", "les", "d", "l", "et", "bis", "ter", "b", "t", "a", "c", "f", "st", "ste", "saint", "sainte",
               "street", "road", "rd", "drive", "dr", "lane", "ln", "suite", "ste", "unit", "apt", "floor", "nagar", "marg"]


def log(*a):
    """Timestamped progress line with peak RSS, to stdout and progress.log."""
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def dump():
    """Write metrics.json (called after every step so a crash still leaves the numbers)."""
    M["runtime_s"] = round(time.time() - T0)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)


def find(name, owner_slug, required=True):
    """Unique /kaggle/input path of file `name` inside the mounted input `owner_slug`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if f"/{owner_slug}/" in p)
    if not required and not h:
        return None
    assert len(h) == 1, (name, owner_slug, h)
    return h[0]


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def blend(df):
    """q = sigmoid(w logit(p) + (1-w) logit(ce)) where the CE scored the pair, p elsewhere."""
    b = 1 / (1 + (-(W_BLEND * lg("p") + (1 - W_BLEND) * lg("ce"))).exp())
    return df.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("q"))


def read_ce(path):
    """CE scores (s1, m, ce) from a CE output file."""
    sch = pl.read_parquet_schema(path)
    col = "ce" if "ce" in sch else [c for c, t in sch.items() if c not in ("s1", "m") and t.is_float()][0]
    log("CE file", path, "rows schema", dict(sch), "->", col)
    return pl.read_parquet(path, columns=["s1", "m", col]).rename({col: "ce"}).with_columns(pl.col("ce").cast(pl.Float64)).unique(["s1", "m"], keep="last")


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def read_src(path, cols=("entity_id", "business_name", "business_address", "country")):
    """A source TSV as strings."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=list(cols))


def exclusive(df, col="q"):
    """Each record keeps only the S1(s) with its maximum score (the base decoder's exclusivity)."""
    return df.filter(pl.col(col) == pl.col(col).max().over("m"))


# ------------------------------------------------------------------------------------------------ profile features
def norm(c):
    """Accent-stripped lower-case alphanumeric text."""
    return (pl.col(c).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())


def legal_tokens(c):
    """Name tokens with dotted legal forms (S.A.R.L., S.A.S.U., ...) collapsed to one token (as final_build.py)."""
    return (pl.col(c).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"\bs\s*\.?\s*a\s*\.?\s*r\s*\.?\s*l\b", "sarl").str.replace_all(r"\bs\s*\.\s*a\s*\.\s*s\s*\.?\s*u\b", "sasu")
            .str.replace_all(r"\bs\s*\.\s*a\s*\.\s*s\b", "sas").str.replace_all(r"\be\s*\.\s*u\s*\.\s*r\s*\.\s*l\b", "eurl")
            .str.replace_all(r"\bs\s*\.\s*a\b\.?", "sa").str.replace_all(r"\bs\s*\.\s*n\s*\.\s*c\b\.?", "snc")
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars().str.split(" "))


def legal_set(c):
    """Sorted set of legal-form tokens of a name, joined."""
    return legal_tokens(c).list.eval(pl.element().filter(pl.element().is_in(LEGAL))).list.unique().list.sort().list.join(",")


def street_key(c):
    """Sorted street-name tokens of the address component holding the first number (no number / street type)."""
    comp = pl.col(c).fill_null("").str.split(",").list.eval(pl.element().filter(pl.element().str.contains(r"\d"))).list.first().fill_null("")
    s = comp.str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars()
    return s.str.split(" ").list.eval(pl.element().filter(~pl.element().is_in(STREET_TYPE) & ~pl.element().str.contains(r"\d")
                                                          & (pl.element().str.len_chars() >= 3))).list.sort().list.join(" ")


def is_abbrev(aw, dw):
    """aw is an abbreviation / typo / expansion of dw (cie~compagnie, frs~freres, c1ub~club)."""
    if aw is None or dw is None:
        return False
    it = iter(dw)
    if all(ch in it for ch in aw):
        return True
    it = iter(aw)
    if all(ch in it for ch in dw):
        return True
    return (len(aw) <= 4 and aw[:1] == dw[:1]) or fuzz.ratio(aw, dw) >= 70


def core_hn(df):
    """Name/address words: nd (S1 core words missing in the record), na (added), aw/dw first added/dropped, same_hn."""
    core = lambda c: norm(c).str.split(" ").list.eval(pl.element().filter(~pl.element().is_in(STOP) & (pl.element() != ""))).list.unique()
    hn = lambda c: norm(c).str.extract(r"(\d+)", 1).str.strip_chars_start("0")
    df = df.with_columns(core("n1").alias("_c1"), core("n2").alias("_c2"), hn("a1").alias("hn1"), hn("a2").alias("hn2"))
    return df.with_columns(
        pl.col("_c1").list.set_difference(pl.col("_c2")).list.len().alias("nd"),
        pl.col("_c2").list.set_difference(pl.col("_c1")).alias("added"),
        pl.col("_c1").list.set_difference(pl.col("_c2")).list.first().alias("dw"),
        pl.when(pl.col("hn1").is_null() | pl.col("hn2").is_null()).then(pl.lit(None, pl.Boolean)).otherwise(pl.col("hn1") == pl.col("hn2")).alias("same_hn"),
    ).with_columns(pl.col("added").list.len().alias("na"), pl.col("added").list.first().alias("aw")).drop("_c1", "_c2")


def profile(df, catv, suf, relax_hn):
    """France match-profile checks on pairs with n1/a1 (S1) and n2/a2 (record); adds a boolean per check and `ok`."""
    df = core_hn(df).with_columns(legal_set("n1").alias("l1"), legal_set("n2").alias("l2"), street_key("a1").alias("sk1"), street_key("a2").alias("sk2"))
    abbrev = pl.struct(["aw", "dw"]).map_elements(lambda s: is_abbrev(s["aw"], s["dw"]), return_dtype=pl.Boolean)
    df = df.with_columns(
        (pl.col("same_hn") == False).fill_null(False).alias("x_hn"),
        ((pl.col("l2") != "") & (pl.col("l1") != pl.col("l2"))).alias("x_legal"),
        ((pl.col("nd") == 1) & (pl.col("na") == 1) & pl.col("aw").is_in(catv) & ~pl.col("aw").is_in(suf) & ~abbrev.fill_null(False)).fill_null(False).alias("x_dp"),
        (pl.col("added").list.eval(pl.element().is_in(DECOY)).list.any() & (pl.col("same_hn") == False)).fill_null(False).alias("x_decoy"),
        ((pl.col("nd") == 0) & (pl.col("na") == 0) & (pl.col("sk1") != "") & (pl.col("sk2") != "") & (pl.col("sk1") != pl.col("sk2"))).alias("x_street"),
    )
    bad = pl.col("x_legal") | pl.col("x_dp") | pl.col("x_decoy") | pl.col("x_street")
    if not relax_hn:
        bad = bad | pl.col("x_hn")
    return df.with_columns((~bad).alias("ok"))


def category_vocab(pairs, min_count, suf):
    """DP vocabulary (as final_build.py): dropped words of one-word swaps (nd = na = 1) seen >= min_count times, no suffix words."""
    sw = core_hn(pairs).filter((pl.col("nd") == 1) & (pl.col("na") == 1))
    v = [w for w in sw.group_by("dw").len().filter(pl.col("len") >= min_count)["dw"].to_list() if w not in suf]
    return v


def rule_k(cands, thr, catv, suf, relax_hn):
    """Rule K on a candidate frame (s1, m, q, k, n1, a1, n2, a2) already restricted to: k <= 2, record unclaimed in the base,
    record's proxy best S1 == s1. Band [LO, thr), profile, best per S1, then each record once."""
    c = cands.filter((pl.col("q") >= LO) & (pl.col("q") < thr))
    c = profile(c, catv, suf, relax_hn)
    fails = {x: int(c[x].sum()) for x in ("x_hn", "x_legal", "x_dp", "x_decoy", "x_street")}
    add = c.filter(pl.col("ok")).sort("q", descending=True).unique("s1", keep="first").sort("q", descending=True).unique("m", keep="first")
    return add, {"band_pairs": c.height, "profile_ok": int(c["ok"].sum()), "fail_counts": fails, "adds": add.height}


# ------------------------------------------------------------------------------------------------ F0.5
def f05(pred, truth, ids):
    """Per-S1 F0.5 frame over ids (s1, country) for predicted pairs `pred` vs `truth` pairs."""
    tp = pred.join(truth, on=["s1", "m"]).group_by("s1").len().rename({"len": "tp"})
    npd = pred.group_by("s1").len().rename({"len": "np"})
    nt = truth.group_by("s1").len().rename({"len": "nt"})
    d = ids.join(tp, on="s1", how="left").join(npd, on="s1", how="left").join(nt, on="s1", how="left").with_columns(
        pl.col("tp").fill_null(0), pl.col("np").fill_null(0), pl.col("nt").fill_null(0))
    f = (pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0).when(pl.col("tp") == 0).then(0.0)
         .otherwise(1.25 * pl.col("tp") / (1.25 * pl.col("tp") + 0.25 * (pl.col("nt") - pl.col("tp")) + (pl.col("np") - pl.col("tp")))))
    return d.with_columns(f.alias("f"))


def kdist(counts, n):
    """Distribution of matches per S1 (0..5, 6+) from an S1->count frame over n S1."""
    c = counts.with_columns(pl.min_horizontal(pl.col("k"), pl.lit(6)).alias("kb")).group_by("kb").len()
    d = {int(r[0]): r[1] for r in c.iter_rows()}
    d[0] = d.get(0, 0) + (n - counts.height)
    return {("6+" if k == 6 else str(k)): round(d.get(k, 0) / n, 5) for k in range(7)} | {"mean": round(float(counts["k"].sum()) / n, 4)}


# ------------------------------------------------------------------------------------------------ steps
def validation(dd):
    """Step 3: the same rule on US/India clean validation."""
    va = pl.read_parquet(find("val_scores.parquet", "ber-dec-train"), columns=["s1", "m", "p"]).unique(["s1", "m"])
    ce = read_ce(find("ce_val.parquet", "ber-ce-base2"))
    va = blend(va.join(ce, on=["s1", "m"], how="left"))
    seen = pl.concat([pl.read_parquet(find("train.parquet", d), columns=["s1"]) for d in ("ber-ce-data", "ber-ce-data2")]).unique()
    tr1 = read_src(f"{dd}/train/train_source1.tsv")
    ids = va.select("s1").unique().join(seen, on="s1", how="anti").join(tr1.select(pl.col("entity_id").alias("s1"), "country"), on="s1").sort("s1")
    va = va.join(ids.select("s1"), on="s1")
    gt = pl.read_csv(f"{dd}/train/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
    truth_all = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
                 .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).unique())
    tk = truth_all.group_by("s1").len().rename({"len": "k"})
    M["train_truth_kdist"] = kdist(tk, gt.height)
    M["train_truth_kdist_matched_S1_P1_P2"] = {"P1": round(tk.filter(pl.col("k") == 1).height / tk.height, 4), "P2": round(tk.filter(pl.col("k") == 2).height / tk.height, 4)}
    truth = truth_all.join(ids.select("s1"), on="s1")
    log("clean val S1", ids.height, "pairs", va.height, "truth pairs", truth.height)
    recs = pl.concat([read_src(f"{dd}/train/train_source{k}.tsv", ("entity_id", "business_name", "business_address")) for k in (2, 3)])
    recs = recs.join(va.select(pl.col("m").alias("entity_id")).unique(), on="entity_id").select(
        pl.col("entity_id").alias("m"), pl.col("business_name").alias("n2"), pl.col("business_address").alias("a2"))
    s1r = tr1.join(ids.select(pl.col("s1").alias("entity_id")), on="entity_id").select(
        pl.col("entity_id").alias("s1"), pl.col("business_name").alias("n1"), pl.col("business_address").alias("a1"))
    n_fr = M["france"]["S1"] if "france" in M else 259000
    catv = category_vocab(va.join(s1r, on="s1").join(recs, on="m").select("n1", "n2", "a1", "a2"), max(5, round(40 * ids.height / n_fr)), SUF_USIN)
    M["val_category_vocab_size"] = len(catv); M["val_category_vocab_sample"] = catv[:40]
    best = exclusive(va).select("s1", "m").with_columns(pl.lit(True).alias("is_best"))
    out = {}
    for thr in (THR_VAL, 0.80, 0.87):
        base = exclusive(va).filter(pl.col("q") >= thr).select("s1", "m")
        k = base.group_by("s1").len().rename({"len": "k"})
        base_f = f05(base, truth, ids)
        c = (va.join(ids.select("s1", "country"), on="s1").join(k, on="s1", how="left").with_columns(pl.col("k").fill_null(0))
             .filter(pl.col("k") <= 2).join(base.select("m").unique(), on="m", how="anti")
             .join(best, on=["s1", "m"]).join(s1r, on="s1").join(recs, on="m"))
        for relax in (True, False):
            name = f"thr{thr}_{'relaxed_hn' if relax else 'strict_hn'}"
            add, st = rule_k(c, thr, catv, SUF_USIN, relax)
            add = add.join(truth.with_columns(pl.lit(1).alias("y")), on=["s1", "m"], how="left").with_columns(pl.col("y").fill_null(0))
            new_f = f05(pl.concat([base, add.select("s1", "m")]), truth, ids)
            r = {**st, "precision": round(float(add["y"].mean()), 4) if add.height else None,
                 "f05_base": round(float(base_f["f"].mean()), 6), "f05_new": round(float(new_f["f"].mean()), 6)}
            r["f05_delta"] = round(r["f05_new"] - r["f05_base"], 6)
            r["by_k"] = {str(kk): {"adds": g.height, "precision": round(float(g["y"].mean()), 4)}
                         for (kk,), g in add.group_by("k") if g.height}
            r["by_country"] = {cc: {"adds": g.height, "precision": round(float(g["y"].mean()), 4)} for (cc,), g in add.group_by("country")}
            add = add.with_columns(pl.col("q").cut([0.65, 0.75, 0.8], labels=["0.55-0.65", "0.65-0.75", "0.75-0.8", "0.8+"]).alias("qb"))
            r["by_q"] = {str(qb): {"adds": g.height, "precision": round(float(g["y"].mean()), 4)} for (qb,), g in add.group_by("qb")}
            r["by_hn"] = {str(h): {"adds": g.height, "precision": round(float(g["y"].mean()), 4)} for (h,), g in add.group_by("same_hn")}
            # delta on the S1 that changed, per k (the break-even check)
            ch = base_f.join(add.select("s1", "k"), on="s1").join(new_f.select("s1", pl.col("f").alias("f2")), on="s1")
            r["mean_f_delta_changed_S1_by_k"] = {str(kk): round(float((g["f2"] - g["f"]).mean()), 4) for (kk,), g in ch.group_by("k")}
            out[name] = r
            log("VAL", name, {x: r[x] for x in ("band_pairs", "profile_ok", "adds", "precision", "f05_delta")}, "by_k", r["by_k"])
            if thr == THR_VAL and relax:
                wr = add.filter(pl.col("y") == 0).head(25).select("k", "q", "n1", "a1", "n2", "a2", "same_hn")
                M["val_wrong_examples"] = wr.rows()
        if thr == THR_VAL:
            M["val_kdist_pred_base"] = kdist(k, ids.height)
            M["val_kdist_truth"] = kdist(truth.group_by("s1").len().rename({"len": "k"}), ids.height)
    M["val"] = out
    g = out[f"thr{THR_VAL}_relaxed_hn"]
    M["gate_val"] = {"precision": g["precision"], "f05_delta": g["f05_delta"], "passes_precision_0.80": bool(g["precision"] is not None and g["precision"] >= 0.80)}
    log("GATE (val part)", M["gate_val"]); dump()


def france(tdir):
    """Steps 1, 2, 4, 5 on test."""
    t1 = read_src(f"{tdir}/test_source1.tsv")
    tec = t1.select(pl.col("entity_id").alias("s1"), "country")
    fr = tec.filter(pl.col("country") == "France").select("s1")
    t23 = pl.concat([read_src(f"{tdir}/test_source{k}.tsv", ("entity_id", "business_name", "business_address")) for k in (2, 3)])
    M["france"] = {"S1": fr.height}
    base_path, v7_path, cand_path = find(BASE, "ber-france-v2"), find(V7, "ber-france-v2"), find(CANDS, "ber-france-v2")
    base, v7, cand = read_lists(base_path, "matched_entity_ids"), read_lists(v7_path, "matched_entity_ids"), read_lists(cand_path, "candidate_entity_ids").unique()
    log("base pairs", base.height, "v7 pairs", v7.height, "cand pairs", cand.height)
    # 1. proxy France blend
    pfr = find("fr_test_scores.parquet", "ber-dec-test3", required=False)
    ts = pl.read_parquet(find("test_scores.parquet", "ber-dec-test3"), columns=["s1", "m", "p"]).unique(["s1", "m"])
    M["dec_test3_has_fr_test_scores"] = pfr is not None
    if pfr:
        f2 = pl.read_parquet(pfr, columns=["s1", "m", "p"]).unique(["s1", "m"]).join(fr, on="s1")
        ts = pl.concat([ts.join(fr, on="s1", how="anti"), f2])
    cefr = read_ce(find("ce_test.parquet", "ber-ce-fr-train"))
    cenew = read_ce(find("ce_test_france_new.parquet", "ber-france-v2"))
    cefr = pl.concat([cefr.join(cenew, on=["s1", "m"], how="anti"), cenew])
    ceb2 = read_ce(find("ce_test.parquet", "ber-ce-base2"))       # US/India pairs only matter for record exclusivity
    ce = pl.concat([ceb2.join(fr, on="s1", how="anti"), cefr.join(fr, on="s1")])
    q = blend(ts.join(ce, on=["s1", "m"], how="left"))
    qf = q.join(fr, on="s1")
    log("proxy pairs", q.height, "France", qf.height, "France with CE", int(qf["ce"].is_not_null().sum()))
    # agreement with base France claims at thr 0.87 (+ exclusivity over all scored pairs)
    best = exclusive(q).select("s1", "m").with_columns(pl.lit(True).alias("is_best"))
    bfr = base.join(fr, on="s1")
    a = (qf.join(best, on=["s1", "m"], how="left").with_columns(pl.col("is_best").fill_null(False))
         .join(bfr.with_columns(pl.lit(True).alias("claimed")), on=["s1", "m"], how="left").with_columns(pl.col("claimed").fill_null(False))
         .with_columns((pl.col("is_best") & (pl.col("q") >= THR_FR)).alias("proxy_claim")))
    agr = {"pairs": a.height, "agreement": round(float((a["claimed"] == a["proxy_claim"]).mean()), 6),
           "claimed_not_proxy": int((a["claimed"] & ~a["proxy_claim"]).sum()), "proxy_not_claimed": int((~a["claimed"] & a["proxy_claim"]).sum()),
           "both": int((a["claimed"] & a["proxy_claim"]).sum()), "base_france_pairs": bfr.height,
           "base_france_pairs_without_proxy_score": bfr.join(qf, on=["s1", "m"], how="anti").height}
    agr["agreement_on_claimed_or_proxy"] = round(agr["both"] / max(1, agr["both"] + agr["claimed_not_proxy"] + agr["proxy_not_claimed"]), 6)
    agr["passes_99.9"] = agr["agreement"] >= 0.999
    M["france"]["blend_agreement"] = agr
    log("France agreement", agr); dump()
    # 2. rule K
    k = bfr.group_by("s1").len().rename({"len": "k"})
    s1r = t1.select(pl.col("entity_id").alias("s1"), pl.col("business_name").alias("n1"), pl.col("business_address").alias("a1"))
    rr = t23.select(pl.col("entity_id").alias("m"), pl.col("business_name").alias("n2"), pl.col("business_address").alias("a2"))
    allfr = cand.join(fr, on="s1").join(s1r, on="s1").join(rr, on="m")
    catv = category_vocab(allfr.select("n1", "n2", "a1", "a2"), 40, SUF_FR)
    M["france"]["category_vocab_size"] = len(catv)
    c = (cand.join(fr, on="s1").join(k, on="s1", how="left").with_columns(pl.col("k").fill_null(0)).filter(pl.col("k") <= 2)
         .join(base.select("m").unique(), on="m", how="anti").join(qf.select("s1", "m", "p", "ce", "q"), on=["s1", "m"])
         .join(best, on=["s1", "m"]).join(s1r, on="s1").join(rr, on="m"))
    log("France k<=2 unclaimed best-S1 candidates", c.height)
    add, st = rule_k(c, THR_FR, catv, SUF_FR, relax_hn=False)
    M["france"]["rule_k"] = st
    M["france"]["adds_by_k"] = {str(kk): g.height for (kk,), g in add.group_by("k")}
    M["france"]["adds_by_hn"] = {str(h): g.height for (h,), g in add.group_by("same_hn")}
    M["france"]["adds_q_quantiles"] = [round(float(x), 4) for x in np.quantile(add["q"].to_numpy(), [0, .25, .5, .75, 1])] if add.height else []
    M["france"]["adds_top_added_words"] = add.group_by("aw").len().sort("len", descending=True).head(25).rows()
    M["france"]["adds_nd_na"] = add.group_by("nd", "na").len().sort("len", descending=True).head(15).rows()
    log("RULE K France", st, "by k", M["france"]["adds_by_k"])
    add.select("s1", "m", "k", "p", "ce", "q", "hn1", "hn2", "aw", "dw", "nd", "na").write_parquet(f"{W}/k_adds_france.parquet")
    random.seed(7)
    ex = add.sample(min(40, add.height), seed=7) if add.height else add
    with open(f"{W}/examples_fr.md", "w") as f:
        f.write("| k | S1 name | S1 address | candidate name | candidate address | blend | p | ce | hn S1 | hn cand |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in ex.iter_rows(named=True):
            cl = lambda s: (s or "").replace("|", "/")
            f.write(f"| {r['k']} | {cl(r['n1'])} | {cl(r['a1'])} | {cl(r['n2'])} | {cl(r['a2'])} | {r['q']:.3f} | {r['p']:.3f} | "
                    f"{'' if r['ce'] is None else round(r['ce'], 3)} | {r['hn1']} | {r['hn2']} |\n")
    # overlap with the v5 bundle (v7 - v6, France)
    v7 = v7.join(fr, on="s1")                                   # France rows only (= v7_kv_fr France)
    v7fr = v7
    bundle = v7fr.join(bfr, on=["s1", "m"], how="anti")
    removed_in_v7 = bfr.join(v7fr, on=["s1", "m"], how="anti")
    ov_pair = add.join(bundle, on=["s1", "m"]).height
    ov_rec = add.join(bundle.select("m").unique(), on="m").height
    ov_s1 = add.join(bundle.select("s1").unique(), on="s1").height
    M["france"]["v5_bundle"] = {"bundle_adds": bundle.height, "bundle_removals": removed_in_v7.height, "K_adds": add.height,
                                "K_same_pair_in_bundle": ov_pair, "K_record_claimed_in_v7": ov_rec, "K_S1_that_got_a_bundle_add": ov_s1}
    log("v5 bundle overlap", M["france"]["v5_bundle"]); dump()
    # 4. k distribution
    n = fr.height
    after_only = pl.concat([bfr, add.select("s1", "m")])
    v7_owned = v7.select("m").unique()
    add_v5 = add.join(v7_owned, on="m", how="anti")
    after_v5 = pl.concat([v7fr, add_v5.select("s1", "m")])
    M["france"]["kdist"] = {"base_v6": kdist(k, n), "K_only": kdist(after_only.group_by("s1").len().rename({"len": "k"}), n),
                            "v7": kdist(v7fr.group_by("s1").len().rename({"len": "k"}), n),
                            "K_plus_v5": kdist(after_v5.group_by("s1").len().rename({"len": "k"}), n)}
    log("France kdist", M["france"]["kdist"]); dump()
    # 5. files
    raw6 = open(base_path, encoding="utf-8", newline="").readlines()
    raw7 = open(v7_path, encoding="utf-8", newline="").readlines()
    frset = set(fr["s1"].to_list())
    assert len(raw6) == len(raw7) and all(x.split("\t", 1)[0] == y.split("\t", 1)[0] for x, y in zip(raw6, raw7))
    M["v8_usin_identical_to_v6_(expected_false_family_adds)"] = all(x == y for x, y in zip(raw6, raw7) if x.split("\t", 1)[0] not in frset)
    in_cand = add.join(cand, on=["s1", "m"]).height
    assert in_cand == add.height, (in_cand, add.height)
    val = find("validate_submission.py", "ml-challenge")
    rep = {}
    for name, addf, src in (("K_only", add, raw6), ("K_plus_v5", add_v5, raw7)):
        adds = {}
        for s, m in addf.select("s1", "m").iter_rows():
            adds.setdefault(s, []).append(m)
        path = f"{W}/{name}.tsv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            for i, (l6, lx) in enumerate(zip(raw6, src)):
                s = l6.split("\t", 1)[0]
                if i == 0 or s not in frset:
                    f.write(l6); continue                       # header and US/India: v6 bytes
                if s not in adds:
                    f.write(lx); continue
                parts = lx.rstrip("\n").split("\t")
                ms = [m for m in (parts[1].split(",") if len(parts) > 1 else []) if m] + adds[s]
                f.write(f"{s}\t{','.join(ms)}\n")
        newl = open(path, encoding="utf-8", newline="").readlines()
        usin_ident = len(newl) == len(raw6) and all(a == b for a, b in zip(raw6, newl) if a.split("\t", 1)[0] not in frset)
        rc = subprocess.run(f"python3 {val} --matching {path} --candidate {cand_path} --test-dir {tdir} --check-ids",
                            shell=True, capture_output=True, text=True)
        log(name, "validator rc", rc.returncode, rc.stdout[-400:], rc.stderr[-300:])
        new = read_lists(path, "matched_entity_ids").join(fr, on="s1")
        dup = new.group_by("m").len().filter(pl.col("len") > 1).height
        rep[name] = {"France_pairs_added_vs_v6": new.join(bfr, on=["s1", "m"], how="anti").height,
                     "France_pairs_removed_vs_v6": bfr.join(new, on=["s1", "m"], how="anti").height,
                     "K_adds_in_file": addf.height, "France_S1_changed_vs_v6": new.join(bfr, on=["s1", "m"], how="anti").select("s1").n_unique(),
                     "records_claimed_twice_France": dup, "US_India_rows_byte_identical_to_v6": usin_ident,
                     "validator": "PASS" if rc.returncode == 0 else "FAIL", "validator_tail": rc.stdout[-400:],
                     "France_matches_per_S1": round(new.height / n, 4)}
    rep["K_adds_dropped_in_plus_v5_record_claimed_in_v7"] = add.height - add_v5.height
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1)
    M["files"] = rep
    log("files", rep); dump()


def main():
    """France first (its S1 count scales the val DP threshold), then the validation gate."""
    tdir = find("test_source1.tsv", "test").rsplit("/", 1)[0]
    dd = find("train_ground_truth.tsv", "train").rsplit("/", 2)[0]
    france(tdir)
    validation(dd)
    g = M["gate_val"]
    M["gate"] = {"val_precision_ge_0.80": g["passes_precision_0.80"], "examples": "judge examples_fr.md by hand"}
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        dump(); log("DONE", M["status"])
