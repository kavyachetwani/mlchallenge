"""fr-empty (CPU): France S1 predicted EMPTY in avg_ce4_v11 -> find their missing match by address / name / acronym keys.

Why: the generator is country-invariant (train P(no match) = 5.6% in US and India). France predicts more empty S1 than that;
each false-empty S1 costs a full 1.0 of F0.5, a wrong add to a TRUE singleton also costs 1.0.
Steps
 1. k = 0 rates on v11: France, US, India (test); train truth P0 per country; val proxy k = 0.
 2. France S1 predicted empty: every test record sharing (a) house number + street key, (b) the core name, or (c) the S1's
    initials (acronym), unclaimed or claimed by another S1. Class = name relation (same / legal-change / typo / web / drop /
    suffix / added / invented / acronym / swap / other) at the same address, or address relation (number-shift /
    hn-missing / empty-address / other-street / other-city) x name relation; "~amb" = the key is shared by > 1 S1.
 3. Labelled analogue on US/India clean val (proxy = dec-train p + ber-ce-base2 CE, w 0.6, thr 0.75, exclusive; ids
    extended with the val-fold S1 that have no scored pair when the fold can be rebuilt), same keys over the FULL train
    S2/S3 pool, S1 the proxy predicts empty. HIDDEN-OWNER CORRECTION: a candidate record whose true owner is a non-val S1
    is dropped (on test its owner is present and claims it). Per class: adds (1 per S1, best by blend then name
    similarity, each record once), precision, F0.5 delta. Keep precision >= 0.80, delta > 0, adds >= 20.
 4. Apply kept classes to France empty S1 (1 add per S1, best by blend, only records unclaimed in v11). 40 examples.
 5. Delta file: v11 with France rows changed only; validator --check-ids.
"""
import glob, json, os, re, subprocess, time, traceback, unicodedata

import numpy as np
import polars as pl
try:
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
except ImportError:                                   # not on every Kaggle image
    subprocess.run("pip install -q rapidfuzz", shell=True)
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein

W = os.environ.get("W", "/kaggle/working")
INP = os.environ.get("INP", "/kaggle/input")
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "polars": pl.__version__}
EPS = 1e-6
W_BLEND, THR_VAL = 0.6, 0.75
BASE, CANDS = "matching_results_avg_ce4_v11.tsv", "candidate_pairs_avg_ce4_v11.tsv"
OUT_M, OUT_C = "matching_results_fr_empty.tsv", "candidate_pairs_fr_empty.tsv"
KEEP_PREC, KEEP_MIN_ADDS = 0.80, 20
NAME_CAP = 50                                          # route (b)/(c) keys shared by more records than this = chain names
LEGAL = ["sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "inc", "llc", "ltd", "corp", "corporation", "co", "company",
         "pvt", "private", "limited", "llp", "lp", "pc", "pa", "plc", "pllc", "incorporated"]
STOP = LEGAL + ["the", "and", "of", "et", "de", "des", "du", "la", "le", "les", "d", "l", "s", "a", "&"]
SUF = {"fils", "groupe", "developpement", "associes", "cie", "services", "frs", "freres", "center", "service", "partners"}
STREET_TYPE = ["rue", "r", "avenue", "av", "ave", "bd", "boulevard", "blvd", "place", "pl", "allee", "all", "ale", "impasse", "imp",
               "chemin", "ch", "che", "route", "rte", "cours", "crs", "square", "sq", "quai", "qu", "passage", "pass", "cite",
               "residence", "res", "voie", "sentier", "esplanade", "parvis", "promenade", "rond", "point", "hameau", "lieu", "dit",
               "no", "n", "numero", "de", "du", "des", "la", "le", "les", "d", "l", "et", "bis", "ter", "quater", "b", "t", "a", "c",
               "f", "st", "ste", "saint", "sainte", "street", "road", "rd", "drive", "dr", "lane", "ln", "suite", "unit", "apt",
               "floor", "nagar", "marg", "way", "court", "ct", "highway", "hwy", "parkway", "pkwy", "circle", "cir", "the", "of",
               "h", "hno", "house", "plot", "door", "block", "sector", "main", "cross"]
STREET_WORD = ["rue", "avenue", "av", "ave", "bd", "boulevard", "blvd", "allee", "impasse", "chemin", "route", "rte", "place",
               "quai", "square", "cours", "passage", "street", "road", "rd", "drive", "lane", "ln", "way", "marg", "highway",
               "parkway", "court", "circle", "esplanade", "promenade", "sentier"]
WEB = re.compile(r"www|https?|\.(com|fr|in|net|org|io|biz|co|info)\b")
SAMEISH = {"same", "legal-change", "typo", "web"}


def log(*a):
    """Timestamped progress line with peak RSS, to stdout and progress.log."""
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if os.uname().sysname == "Linux" else 1e9)
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def dump():
    """Write metrics.json (after every step, so a crash still leaves the numbers)."""
    M["runtime_s"] = round(time.time() - T0)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)


def find(name, owner_slug, required=True):
    """Unique input path of file `name` inside the mounted input `owner_slug`."""
    h = sorted(p for p in set(glob.glob(f"{INP}/**/{name}", recursive=True)) if f"/{owner_slug}/" in p)
    if not required and not h:
        return None
    assert len(h) == 1, (name, owner_slug, h)
    return h[0]


def read_src(path):
    """A source TSV as strings."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False,
                       columns=["entity_id", "business_name", "business_address", "country"])


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def read_ce(path):
    """CE scores (s1, m, ce) from a CE output file."""
    sch = pl.read_parquet_schema(path)
    col = "ce" if "ce" in sch else [c for c, t in sch.items() if c not in ("s1", "m") and t.is_float()][0]
    return pl.read_parquet(path, columns=["s1", "m", col]).rename({col: "ce"}).with_columns(pl.col("ce").cast(pl.Float64)).unique(["s1", "m"], keep="last")


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def blend(df):
    """q = sigmoid(w logit(p) + (1-w) logit(ce)) where the CE scored the pair, p elsewhere."""
    b = 1 / (1 + (-(W_BLEND * lg("p") + (1 - W_BLEND) * lg("ce"))).exp())
    return df.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("q"))


def exclusive(df, col="q"):
    """Each record keeps only the S1(s) with its maximum score (the base decoder's exclusivity)."""
    return df.filter(pl.col(col) == pl.col(col).max().over("m"))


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


# ------------------------------------------------------------------------------------------------ keys (vectorised)
def fold_expr(c):
    """Accent-stripped lower case."""
    return pl.col(c).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()


def keys(df):
    """Adds hn, sk, loc (locality tokens), core (ordered core name tokens), corekey, acr (S1 initials), racr (record
    compact acronym), aempty to a frame with columns id, name, addr, country."""
    f = fold_expr("addr")
    comps = f.str.split(",")
    num = comps.list.eval(pl.element().filter(pl.element().str.contains(r"\b\d{1,4}[a-z]?\b"))).list.first()
    sw = "|".join(STREET_WORD)
    strc = comps.list.eval(pl.element().filter(pl.element().str.contains(rf"\b({sw})\b"))).list.first()
    df = df.with_columns(num.alias("_num"), strc.alias("_str"), f.alias("_f"))
    sc = pl.coalesce(pl.col("_num"), pl.col("_str")).fill_null("")
    sct = sc.str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars().str.split(" ")
    sk = sct.list.eval(pl.element().filter(~pl.element().is_in(STREET_TYPE) & ~pl.element().str.contains(r"\d")
                                           & (pl.element().str.len_chars() >= 3))).list.unique().list.sort()
    toks = pl.col("_f").str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars().str.split(" ")
    ntok = (fold_expr("name").str.replace_all(r"\bs\s*\.?\s*a\s*\.?\s*r\s*\.?\s*l\b", "sarl")
            .str.replace_all(r"\bs\s*\.\s*a\s*\.\s*s\s*\.?\s*u\b", "sasu").str.replace_all(r"\bs\s*\.\s*a\s*\.\s*s\b", "sas")
            .str.replace_all(r"\be\s*\.\s*u\s*\.\s*r\s*\.\s*l\b", "eurl")
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars().str.split(" "))
    df = df.with_columns(
        pl.col("_num").str.extract(r"\b(\d{1,4})[a-z]?\b", 1).str.strip_chars_start("0").alias("hn"),
        sk.list.join(" ").alias("sk"), sk.alias("_skl"),
        toks.list.eval(pl.element().filter(~pl.element().str.contains(r"\d") & (pl.element().str.len_chars() >= 3)
                                           & ~pl.element().is_in(STREET_TYPE))).list.unique().alias("_loc"),
        ntok.list.eval(pl.element().filter(~pl.element().is_in(STOP) & (pl.element() != ""))).alias("core"),
        (pl.col("addr").fill_null("").str.replace_all(r"[\s,<>.\-]+", "") == "").alias("aempty"),
    )
    df = df.with_columns(
        pl.col("_loc").list.set_difference(pl.col("_skl")).alias("loc"),
        pl.col("core").list.unique().list.sort().list.join(" ").alias("corekey"),
        pl.when(pl.col("core").list.len() >= 2).then(pl.col("core").list.eval(pl.element().str.slice(0, 1)).list.join("")).alias("acr"),
        pl.when((pl.col("core").list.len() == 1) | (pl.col("core").list.eval(pl.element().str.len_chars() == 1).list.all()
                                                    & (pl.col("core").list.len() >= 2)))
        .then(pl.col("core").list.join("")).alias("racr"),
    )
    return df.with_columns(pl.when(pl.col("hn") == "").then(pl.lit("0")).otherwise(pl.col("hn")).alias("hn")).drop(
        "_num", "_str", "_f", "_skl", "_loc")


def city_filter(s1k):
    """Per country, locality tokens in > 1% of the country's S1 (regions / states / country names) are dropped."""
    n = s1k.group_by("country").len().rename({"len": "n"})
    t = (s1k.select("country", "id", "loc").explode("loc").filter(pl.col("loc").is_not_null()).unique()
         .group_by("country", "loc").len().join(n, on="country").filter(pl.col("len") > 0.01 * pl.col("n")))
    return t.select("country", "loc")


def city_tokens(df, bad):
    """loc minus the region tokens of its country."""
    b = bad.group_by("country").agg(pl.col("loc").alias("_bad"))
    return df.join(b, on="country", how="left").with_columns(
        pl.col("loc").list.set_difference(pl.col("_bad").fill_null([])).alias("city")).drop("_bad")


# ------------------------------------------------------------------------------------------------ name relation
def fold(s):
    """Accent-stripped lower case (python)."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", (s or "").lower()) if not unicodedata.combining(ch))


TOK = re.compile(r"[^\W_]+")
STOPS = set(STOP)
LEGALS = set(LEGAL)


def ncore(n):
    """(tokens, core tokens) of a name, dotted legal forms collapsed."""
    f = fold(n)
    f = re.sub(r"\bs\s*\.?\s*a\s*\.?\s*r\s*\.?\s*l\b", "sarl", f)
    f = re.sub(r"\bs\s*\.\s*a\s*\.\s*s\s*\.?\s*u\b", "sasu", f)
    f = re.sub(r"\bs\s*\.\s*a\s*\.\s*s\b", "sas", f)
    f = re.sub(r"\be\s*\.\s*u\s*\.\s*r\s*\.\s*l\b", "eurl", f)
    t = TOK.findall(f)
    return t, [x for x in t if x not in STOPS]


def is_abbr(a, b):
    """a is an abbreviation of b: same first letter, subsequence, clearly shorter."""
    if len(a) >= len(b) or a[:1] != b[:1] or len(a) > max(5, len(b) - 2):
        return False
    it = iter(b)
    return all(ch in it for ch in a)


def nclass(n1, n2):
    """Name class of record name n2 vs S1 name n1 (census classes)."""
    f2 = fold(n2)
    t1, c1 = ncore(n1); t2, c2 = ncore(n2)
    r1, r2 = "".join(t1), "".join(t2)
    if r1 == r2 or sorted(c1) == sorted(c2) and c1:
        return "same" if {x for x in t1 if x in LEGALS} == {x for x in t2 if x in LEGALS} else "legal-change"
    if WEB.search(f2) and c1 and "".join(c1)[:6] in re.sub(r"[^a-z0-9]", "", f2):
        return "web"
    if c1 and len(c1) == len(c2):
        for a1, a2 in ((c1, c2), (sorted(c1), sorted(c2))):
            kinds = []
            for x, y in zip(a1, a2):
                if x == y:
                    continue
                if min(len(x), len(y)) >= 3 and Levenshtein.distance(x, y) <= 1:
                    kinds.append("t")
                elif is_abbr(x, y) or is_abbr(y, x):
                    kinds.append("t")
                else:
                    kinds.append("x")
            if kinds and "x" not in kinds:
                return "typo"
    s1c, s2c = set(c1), set(c2)
    if c2 and s2c < s1c:
        return "drop"
    if c1 and s1c < s2c:
        return "suffix" if (s2c - s1c) <= SUF else "added"
    comp2 = "".join(c2)
    if len(c1) >= 2 and (len(c2) == 1 or (c2 and all(len(x) == 1 for x in c2))) and comp2 == "".join(x[0] for x in c1):
        return "acronym"
    if len(c2) == 1 and not (s2c & s1c):
        return "invented"
    if s1c & s2c:
        return "swap"
    return "other"


def arel_expr():
    """Address relation of record (suffix 2) vs S1 (suffix 1)."""
    samecity = pl.col("city1").list.set_intersection(pl.col("city2")).list.len() > 0
    return (pl.when(pl.col("aempty2")).then(pl.lit("empty-address"))
            .when((pl.col("sk1") != "") & (pl.col("sk1") == pl.col("sk2")) & (pl.col("hn1") == pl.col("hn2"))).then(pl.lit("same-addr"))
            .when((pl.col("sk1") != "") & (pl.col("sk1") == pl.col("sk2")) & pl.col("hn1").is_not_null() & pl.col("hn2").is_not_null())
            .then(pl.lit("number-shift"))
            .when((pl.col("sk1") != "") & (pl.col("sk1") == pl.col("sk2"))).then(pl.lit("hn-missing"))
            .when(samecity).then(pl.lit("other-street")).otherwise(pl.lit("other-city")))


# ------------------------------------------------------------------------------------------------ candidate listing
def candidates(emp, s1all, rec):
    """All (s1, m) with s1 in `emp` (keyed S1 frame) sharing (a) hn+sk, (b) corekey, (c) acronym with record frame `rec`.
    `amb` = number of S1 in the whole country (s1all) sharing the key that produced the pair (min over routes)."""
    out = []
    ka = s1all.filter(pl.col("hn").is_not_null() & (pl.col("sk") != "")).group_by("country", "hn", "sk").agg(pl.col("id").n_unique().alias("nk"))
    a = (emp.filter(pl.col("hn").is_not_null() & (pl.col("sk") != "")).select("s1", "country", "hn", "sk")
         .join(rec.filter(pl.col("hn").is_not_null() & (pl.col("sk") != "")).select("m", "country", "hn", "sk"), on=["country", "hn", "sk"])
         .join(ka, on=["country", "hn", "sk"]).select("s1", "m", "nk", pl.lit("a").alias("route")))
    out.append(a)
    kb = s1all.filter(pl.col("corekey") != "").group_by("country", "corekey").agg(pl.col("id").n_unique().alias("nk"))
    rb = rec.filter(pl.col("corekey") != "").select("m", "country", "corekey")
    rbn = rb.group_by("country", "corekey").len().filter(pl.col("len") <= NAME_CAP).drop("len")
    b = (emp.filter(pl.col("corekey") != "").select("s1", "country", "corekey").join(rbn, on=["country", "corekey"])
         .join(rb, on=["country", "corekey"]).join(kb, on=["country", "corekey"]).select("s1", "m", "nk", pl.lit("b").alias("route")))
    out.append(b)
    kc = s1all.filter(pl.col("acr").is_not_null()).group_by("country", "acr").agg(pl.col("id").n_unique().alias("nk"))
    rc = rec.filter(pl.col("racr").is_not_null() & (pl.col("racr").str.len_chars() >= 2)).select("m", "country", pl.col("racr").alias("acr"))
    rcn = rc.group_by("country", "acr").len().filter(pl.col("len") <= NAME_CAP).drop("len")
    c = (emp.filter(pl.col("acr").is_not_null()).select("s1", "country", "acr").join(rcn, on=["country", "acr"])
         .join(rc, on=["country", "acr"]).join(kc, on=["country", "acr"]).select("s1", "m", "nk", pl.lit("c").alias("route")))
    out.append(c)
    p = pl.concat(out).group_by("s1", "m").agg(pl.col("route").unique().sort().str.join("").alias("routes"), pl.col("nk").min().alias("nk"))
    log("routes a/b/c pairs", a.height, b.height, c.height, "union", p.height)
    return p


def classify(p, s1k, reck):
    """Attach S1/record fields, address relation, name class and the class key."""
    a = s1k.select(pl.col("id").alias("s1"), pl.col("name").alias("n1"), pl.col("addr").alias("a1"), pl.col("hn").alias("hn1"),
                   pl.col("sk").alias("sk1"), pl.col("city").alias("city1"), "country")
    b = reck.select(pl.col("id").alias("m"), pl.col("name").alias("n2"), pl.col("addr").alias("a2"), pl.col("hn").alias("hn2"),
                    pl.col("sk").alias("sk2"), pl.col("city").alias("city2"), pl.col("aempty").alias("aempty2"))
    p = p.join(a, on="s1").join(b, on="m").with_columns(arel_expr().alias("arel"))
    nn = p.select("n1", "n2").unique()
    nn = nn.with_columns(pl.Series("nclass", [nclass(x, y) for x, y in nn.iter_rows()], dtype=pl.String),
                         pl.Series("sim", [fuzz.token_set_ratio(fold(x), fold(y)) for x, y in nn.iter_rows()], dtype=pl.Float64))
    p = p.join(nn, on=["n1", "n2"], how="left")
    cls = pl.when(pl.col("arel") == "same-addr").then(pl.col("nclass")).otherwise(pl.col("arel") + ":" + pl.col("nclass"))
    return p.with_columns(cls.alias("cls0"), (cls + pl.when(pl.col("nk") > 1).then(pl.lit("~amb")).otherwise(pl.lit(""))).alias("cls"))


def pick(c):
    """1 add per S1 (best blend, then name similarity, then id), then each record once (best blend)."""
    c = c.with_columns(pl.col("q").fill_null(-1.0).alias("_q"))
    c = c.sort(["_q", "sim", "m"], descending=[True, True, False]).unique("s1", keep="first")
    return c.sort(["_q", "sim", "s1"], descending=[True, True, False]).unique("m", keep="first").drop("_q")


# ------------------------------------------------------------------------------------------------ steps
def kdist0(pairs, ids):
    """k = 0 rate per country over ids (s1, country) for predicted pairs."""
    k = ids.join(pairs.select("s1").unique().with_columns(pl.lit(1).alias("has")), on="s1", how="left")
    return {c: {"S1": g.height, "k0": int(g["has"].is_null().sum()), "k0_rate": round(float(g["has"].is_null().mean()), 5)}
            for (c,), g in k.group_by("country")}


def validation(dd):
    """Step 3: class table on US/India clean val with the hidden-owner correction."""
    va = pl.read_parquet(find("val_scores.parquet", "ber-dec-train"), columns=["s1", "m", "p"]).unique(["s1", "m"])
    va = blend(va.join(read_ce(find("ce_val.parquet", "ber-ce-base2")), on=["s1", "m"], how="left"))
    seen = pl.concat([pl.read_parquet(find("train.parquet", d), columns=["s1"]) for d in ("ber-ce-data", "ber-ce-data2")]).unique()
    tr1 = read_src(f"{dd}/train/train_source1.tsv")
    scored = va.select("s1").unique().join(seen, on="s1", how="anti")
    ids = scored.join(tr1.select(pl.col("entity_id").alias("s1"), "country"), on="s1").sort("s1")
    # extend with val-fold S1 without any scored pair (run.py: is_val = hash(13) % 10 == 0, stage-2 slice = hash(11) % 1000 range)
    t = tr1.select(pl.col("entity_id").alias("s1"), "country").with_columns(
        ((pl.col("s1").hash(13) % 10) == 0).alias("isv"), (pl.col("s1").hash(11) % 1000).alias("h"))
    sc = t.join(scored, on="s1")
    cov = float(sc["isv"].mean())
    hlo, hhi = int(sc["h"].min()), int(sc["h"].max())
    M["val_fold_rebuild"] = {"scored_S1": scored.height, "scored_in_isv": round(cov, 5), "h_range": [hlo, hhi]}
    if cov >= 0.999:
        ext = (t.filter(pl.col("isv") & (pl.col("h") >= hlo) & (pl.col("h") <= hhi)).select("s1", "country")
               .join(seen, on="s1", how="anti").join(ids.select("s1"), on="s1", how="anti"))
        M["val_fold_rebuild"]["extra_S1_without_scored_pairs"] = ext.height
        ids_ext = pl.concat([ids, ext]).sort("s1")
    else:
        M["val_fold_rebuild"]["extra_S1_without_scored_pairs"] = None
        ids_ext = ids
    log("val ids scored", ids.height, "extended", ids_ext.height, M["val_fold_rebuild"])
    gt = pl.read_csv(f"{dd}/train/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
    truth_all = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
                 .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).unique())
    M["train_truth_P0"] = kdist0(truth_all, tr1.select(pl.col("entity_id").alias("s1"), "country"))
    log("train truth P0", M["train_truth_P0"])
    va = va.join(ids.select("s1"), on="s1")
    base = exclusive(va).filter(pl.col("q") >= THR_VAL).select("s1", "m")
    res = {}
    recs = pl.concat([read_src(f"{dd}/train/train_source{k}.tsv") for k in (2, 3)]).rename(
        {"entity_id": "id", "business_name": "name", "business_address": "addr"})
    s1all = keys(tr1.rename({"entity_id": "id", "business_name": "name", "business_address": "addr"}))
    bad = city_filter(s1all)
    s1all = city_tokens(s1all, bad)
    reck = city_tokens(keys(recs), bad)
    log("train keyed: S1", s1all.height, "records", reck.height)
    for tag, idset in (("scored", ids), ("extended", ids_ext)):
        truth = truth_all.join(idset.select("s1"), on="s1")
        M.setdefault("val_k0", {})[tag] = {"proxy": kdist0(base, idset), "truth": kdist0(truth, idset)}
        log("val k0", tag, M["val_k0"][tag])
    idset = ids_ext
    truth = truth_all.join(idset.select("s1"), on="s1")
    emp = idset.join(base.select("s1").unique(), on="s1", how="anti")
    empk = s1all.join(emp.select(pl.col("s1").alias("id")), on="id").rename({"id": "s1"})
    owner = truth_all.select("m", pl.col("s1").alias("owner")).unique("m")
    p = candidates(empk, s1all, reck.rename({"id": "m"}))
    p = classify(p, s1all, reck)
    p = (p.join(va.select("s1", "m", "q"), on=["s1", "m"], how="left")
         .join(base.select("m").unique().with_columns(pl.lit(1).alias("claimed")), on="m", how="left")
         .join(owner, on="m", how="left")
         .join(idset.select(pl.col("s1").alias("owner"), pl.lit(1).alias("owner_val")), on="owner", how="left")
         .with_columns(pl.col("claimed").fill_null(0), (pl.col("owner") == pl.col("s1")).fill_null(False).alias("y"),
                       pl.when(pl.col("owner").is_null()).then(pl.lit("none")).when(pl.col("owner_val").is_null()).then(pl.lit("nonval"))
                       .otherwise(pl.lit("val")).alias("otype")))
    elig_raw = p.filter(pl.col("claimed") == 0)
    elig = elig_raw.filter(pl.col("otype") != "nonval")                    # hidden-owner correction
    M["val_empty"] = {"empty_S1": emp.height, "truly_empty_among_them": emp.join(truth.select("s1").unique(), on="s1", how="anti").height,
                      "empty_S1_with_candidate": p.select("s1").n_unique(), "cand_pairs": p.height,
                      "eligible_raw": elig_raw.height, "eligible_corrected": elig.height,
                      "otype_counts_unclaimed": dict(elig_raw.group_by("otype").len().rows())}
    log("val empty", M["val_empty"])
    base_f = f05(base, truth, idset)
    fb = float(base_f["f"].mean())
    rows = []
    for level in ("cls", "cls0"):
        for (cl,), g in elig.group_by(level):
            add = pick(g)
            add_raw = pick(elig_raw.filter(pl.col(level) == cl))
            nf = f05(pl.concat([base, add.select("s1", "m")]), truth, idset)
            rows.append({"level": level, "class": cl, "pairs": g.height, "S1": g.select("s1").n_unique(), "adds": add.height,
                         "precision": round(float(add["y"].mean()), 4) if add.height else None,
                         "delta": round(float(nf["f"].mean()) - fb, 7),
                         "delta_per_add": round((float(nf["f"].mean()) - fb) * idset.height / max(1, add.height), 4),
                         "adds_raw": add_raw.height, "precision_raw": round(float(add_raw["y"].mean()), 4) if add_raw.height else None,
                         "with_q": int(add["q"].is_not_null().sum())})
    tab = pl.DataFrame(rows).sort("level", "adds", descending=[False, True])
    tab = tab.with_columns(((pl.col("precision") >= KEEP_PREC) & (pl.col("delta") > 0) & (pl.col("adds") >= KEEP_MIN_ADDS)).alias("keep"))
    tab.write_csv(f"{W}/val_class_table.csv")
    kept = tab.filter((pl.col("level") == "cls") & pl.col("keep"))["class"].to_list()
    M["val_kept_classes"] = kept
    # combined kept classes
    add = pick(elig.filter(pl.col("cls").is_in(kept))) if kept else elig.head(0)
    nf = f05(pl.concat([base, add.select("s1", "m")]), truth, idset)
    M["val_combined"] = {"adds": add.height, "precision": round(float(add["y"].mean()), 4) if add.height else None,
                         "delta": round(float(nf["f"].mean()) - fb, 7), "f05_base": round(fb, 6), "ids": idset.height,
                         "delta_per_add": round((float(nf["f"].mean()) - fb) * idset.height / max(1, add.height), 4),
                         "k0_after": kdist0(pl.concat([base, add.select("s1", "m")]), idset)}
    wr = add.filter(~pl.col("y")).head(30).select("cls", "q", "n1", "a1", "n2", "a2", "otype")
    M["val_wrong_examples"] = wr.rows()
    log("val kept", kept, M["val_combined"]); dump()
    return tab, kept


def france(tdir, tab, kept):
    """Steps 1, 2, 4, 5 on test."""
    t1 = read_src(f"{tdir}/test_source1.tsv")
    ids = t1.select(pl.col("entity_id").alias("s1"), "country")
    fr = ids.filter(pl.col("country") == "France").select("s1")
    base_path, cand_path = find(BASE, "ber-france-v2"), find(CANDS, "ber-france-v2")
    base = read_lists(base_path, "matched_entity_ids").unique()
    cand = read_lists(cand_path, "candidate_entity_ids").unique()
    M["test_k0_v11"] = kdist0(base, ids)
    log("test k0 v11", M["test_k0_v11"]); dump()
    # proxy France blend for ranking (dec-test3 p + French CE), as fr-k
    ts = pl.read_parquet(find("test_scores.parquet", "ber-dec-test3"), columns=["s1", "m", "p"]).unique(["s1", "m"])
    pfr = find("fr_test_scores.parquet", "ber-dec-test3", required=False)
    if pfr:
        ts = pl.concat([ts.join(fr, on="s1", how="anti"), pl.read_parquet(pfr, columns=["s1", "m", "p"]).unique(["s1", "m"]).join(fr, on="s1")])
    ts = ts.join(fr, on="s1")
    cefr = read_ce(find("ce_test.parquet", "ber-ce-fr-train"))
    cenew = read_ce(find("ce_test_france_new.parquet", "ber-france-v2"))
    cefr = pl.concat([cefr.join(cenew, on=["s1", "m"], how="anti"), cenew]).join(fr, on="s1")
    q = blend(ts.join(cefr, on=["s1", "m"], how="left"))
    recs = pl.concat([read_src(f"{tdir}/test_source{k}.tsv") for k in (2, 3)]).rename(
        {"entity_id": "id", "business_name": "name", "business_address": "addr"})
    s1all = keys(t1.rename({"entity_id": "id", "business_name": "name", "business_address": "addr"}))
    bad = city_filter(s1all)
    s1all = city_tokens(s1all, bad)
    reck = city_tokens(keys(recs), bad)
    emp = fr.join(base.select("s1").unique(), on="s1", how="anti")
    empk = s1all.join(emp.select(pl.col("s1").alias("id")), on="id").rename({"id": "s1"})
    p = candidates(empk, s1all, reck.rename({"id": "m"}))
    p = classify(p, s1all, reck)
    p = (p.join(q.select("s1", "m", "q"), on=["s1", "m"], how="left")
         .join(base.select("m", pl.col("s1").alias("claimed_by")).unique("m"), on="m", how="left")
         .join(cand.with_columns(pl.lit(1).alias("in_cand")), on=["s1", "m"], how="left")
         .with_columns(pl.col("in_cand").fill_null(0)))
    elig = p.filter(pl.col("claimed_by").is_null())
    # class census (step 2)
    cen = (p.group_by("cls").agg(pl.len().alias("pairs"), pl.col("s1").n_unique().alias("S1"),
                                 pl.col("claimed_by").is_null().sum().alias("unclaimed"),
                                 pl.col("claimed_by").is_not_null().sum().alias("claimed_by_other"),
                                 pl.col("in_cand").sum().alias("ever_cand"))
           .join(elig.group_by("cls").agg(pl.col("s1").n_unique().alias("S1_with_unclaimed")), on="cls", how="left")
           .sort("S1", descending=True))
    cen.write_csv(f"{W}/france_empty_census.csv")
    M["france_empty"] = {"France_S1": fr.height, "empty_S1": emp.height, "empty_rate": round(emp.height / fr.height, 5),
                         "empty_S1_with_any_candidate": p.select("s1").n_unique(),
                         "empty_S1_with_unclaimed_candidate": elig.select("s1").n_unique(), "pairs": p.height,
                         "unclaimed_pairs": elig.height, "routes": dict(p.group_by("routes").len().rows())}
    log("France empty", M["france_empty"]); dump()
    # step 4: apply kept classes
    add = pick(elig.filter(pl.col("cls").is_in(kept))) if kept else elig.head(0)
    vt = tab.filter(pl.col("level") == "cls").select("class", "precision", "delta_per_add")
    per = (add.group_by("cls").len().join(vt, left_on="cls", right_on="class", how="left")
           .with_columns((pl.col("len") * pl.col("delta_per_add") / ids.height).alias("est_lb")).sort("len", descending=True))
    M["france_adds"] = {"adds": add.height, "per_class": per.rows(named=True),
                        "est_LB_delta_from_val_delta_per_add": round(float(per["est_lb"].sum()), 6) if per.height else 0.0,
                        "with_q": int(add["q"].is_not_null().sum()), "in_candidate_list": int(add["in_cand"].sum())}
    after = pl.concat([base.join(fr, on="s1"), add.select("s1", "m")])
    M["france_k0"] = {"before": round(emp.height / fr.height, 5),
                      "after": round((fr.height - after.select("s1").n_unique()) / fr.height, 5)}
    log("France adds", M["france_adds"], "k0", M["france_k0"]); dump()
    add.select("s1", "m", "cls", "routes", "q", "sim", "n1", "a1", "n2", "a2").write_parquet(f"{W}/fr_empty_adds.parquet")
    p.select("s1", "m", "cls", "routes", "nk", "q", "sim", "claimed_by", "in_cand", "n1", "a1", "n2", "a2").write_parquet(f"{W}/fr_empty_cands.parquet")
    cl = lambda s: (s or "").replace("|", "/")
    with open(f"{W}/examples_fr.md", "w") as f:
        f.write("## 40 France adds\n\n| class | q | S1 name | S1 address | record name | record address |\n|---|---|---|---|---|---|\n")
        for r in (add.sample(min(40, add.height), seed=7) if add.height else add).sort("cls").iter_rows(named=True):
            f.write(f"| {r['cls']} | {'' if r['q'] is None else round(r['q'], 3)} | {cl(r['n1'])} | {cl(r['a1'])} | {cl(r['n2'])} | {cl(r['a2'])} |\n")
        f.write("\n## Per-class candidate samples (unclaimed, empty France S1)\n")
        for c in cen.head(25)["cls"].to_list():
            g = elig.filter(pl.col("cls") == c)
            if not g.height:
                continue
            f.write(f"\n### {c} ({g.height} unclaimed pairs)\n\n| q | S1 name | S1 address | record name | record address |\n|---|---|---|---|---|\n")
            for r in g.sample(min(6, g.height), seed=1).iter_rows(named=True):
                f.write(f"| {'' if r['q'] is None else round(r['q'], 3)} | {cl(r['n1'])} | {cl(r['a1'])} | {cl(r['n2'])} | {cl(r['a2'])} |\n")
    # step 5: files
    frset = set(fr["s1"].to_list())
    assert set(add["s1"].to_list()) <= frset
    add_d = {}
    for s, m in add.select("s1", "m").iter_rows():
        add_d.setdefault(s, []).append(m)
    for src, dst in ((base_path, OUT_M), (cand_path, OUT_C)):
        raw = open(src, encoding="utf-8", newline="").readlines()
        with open(f"{W}/{dst}", "w", encoding="utf-8", newline="") as fo:
            for i, l in enumerate(raw):
                s = l.split("\t", 1)[0]
                if i == 0 or s not in add_d:
                    fo.write(l); continue
                parts = l.rstrip("\r\n").split("\t")
                ms = [x for x in (parts[1].split(",") if len(parts) > 1 else []) if x]
                ms += [x for x in add_d[s] if x not in ms]
                fo.write(f"{s}\t{','.join(ms)}\n")
    rawb = open(base_path, encoding="utf-8", newline="").readlines()
    newl = open(f"{W}/{OUT_M}", encoding="utf-8", newline="").readlines()
    usin_ident = len(newl) == len(rawb) and all(a == b for a, b in zip(rawb, newl) if a.split("\t", 1)[0] not in frset)
    val = find("validate_submission.py", "ml-challenge")
    rc = subprocess.run(f"python3 {val} --matching {W}/{OUT_M} --candidate {W}/{OUT_C} --test-dir {tdir} --check-ids",
                        shell=True, capture_output=True, text=True)
    new = read_lists(f"{W}/{OUT_M}", "matched_entity_ids")
    bfr, nfr = base.join(fr, on="s1"), new.join(fr, on="s1")
    rep = {"France_pairs_added_vs_v11": nfr.join(bfr, on=["s1", "m"], how="anti").height,
           "France_pairs_removed_vs_v11": bfr.join(nfr, on=["s1", "m"], how="anti").height,
           "France_S1_changed": nfr.join(bfr, on=["s1", "m"], how="anti").select("s1").n_unique(),
           "records_on_two_S1_new": new.group_by("m").len().filter(pl.col("len") > 1).height,
           "records_on_two_S1_base": base.group_by("m").len().filter(pl.col("len") > 1).height,
           "US_India_rows_byte_identical_to_v11": usin_ident, "validator": "PASS" if rc.returncode == 0 else "FAIL",
           "validator_tail": (rc.stdout + rc.stderr)[-600:]}
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1)
    M["files"] = rep
    log("files", rep)


def main():
    """Val class table first (it decides the kept classes), then France."""
    dd = find("train_ground_truth.tsv", "ml-challenge").rsplit("/", 2)[0]
    tab, kept = validation(dd)
    france(f"{dd}/test", tab, kept)
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        dump(); log("DONE", M["status"])
