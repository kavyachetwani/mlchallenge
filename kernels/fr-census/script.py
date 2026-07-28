"""fr-census (CPU): France address x name census at a unique S1 address, and the adds for the flagged cells. France only.

Method (Jivansh's, EXPERIMENTS.md "France invented-name records" / "Name-type census"): for a record class whose best S1
address match is unique, compare the TRAIN match rate (US / India labels) with the TEST claim rate per country (base file).
Where train >= 95% in both US and India, US / India test claim ~= train (the model handles the class there) and France's
claim rate is >= 10 points lower with >= 300 unclaimed France records, add the unclaimed France records of the class.

Base = matching_results_avg_ce4_v11.tsv (jvmusic/ber-france-v2), candidate file candidate_pairs_avg_ce4_v11.tsv.

Grid (record vs its unique best S1):
  ADDRESS  A-path, key (house number, street key) unique among the country's S1:
             exact / reordered (same components, other order) / diff_city (city components disjoint) /
             unit (suite/unit/bureau... added or dropped) / hnsk_other (same number + street, other noise)
           BC-path, record's (number, street) not an S1 key; key (street key, city) unique:
             hn_missing_rec (S1 has a number, record not) / hn_only_rec (record has one, S1 not) /
             hn_changed (both, different) / hn_none (neither)
           D-path, record has no street component: key (city, sorted name core) unique: city_only
           empty record address: skipped (already covered)
  NAME     same / accent / legal_only / reorder / abbrev / typo1 / dropped / added_suffix / added_other / other
           (other = invented, acronym, swaps: handled / excluded earlier)
Writes progress.log, metrics.json, census.csv, census.md, flagged.json, examples.md, adds.parquet,
matching_results_fr_census.tsv, candidate_pairs_fr_census.tsv, diff_report.json.
"""
import glob, json, os, re, subprocess, time, traceback, unicodedata

import polars as pl
try:
    from rapidfuzz.distance import Levenshtein
except ImportError:                                   # not on every Kaggle image
    subprocess.run("pip install -q rapidfuzz", shell=True)
    from rapidfuzz.distance import Levenshtein

W = os.environ.get("W", "/kaggle/working")
INP = os.environ.get("INP", "/kaggle/input")
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
BASE, CANDS = "matching_results_avg_ce4_v11.tsv", "candidate_pairs_avg_ce4_v11.tsv"
OUT_M, OUT_C = "matching_results_fr_census.tsv", "candidate_pairs_fr_census.tsv"
TRAIN_MIN, TEST_TOL, FR_GAP, FR_MIN_UNCL = 0.95, 0.05, 0.10, 300
LEGAL = {"sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "ei", "inc", "llc", "ltd", "corp", "corporation", "co", "company",
         "pvt", "private", "limited", "llp", "lp", "pc", "pa", "plc", "pllc", "incorporated"}
STOP = LEGAL | {"the", "and", "of", "et", "de", "des", "du", "la", "le", "les", "d", "l", "s", "a"}
SUF = {"fils", "groupe", "developpement", "associes", "cie", "services", "frs", "freres", "center", "service", "partners"}
STREET_TYPE = {"rue", "r", "avenue", "av", "ave", "bd", "boulevard", "blvd", "place", "pl", "allee", "all", "ale", "impasse", "imp",
               "chemin", "ch", "che", "route", "rte", "cours", "crs", "square", "sq", "quai", "qu", "passage", "pass", "cite",
               "residence", "res", "voie", "sentier", "esplanade", "parvis", "promenade", "rond", "point", "hameau", "lieu", "dit",
               "no", "n", "numero", "de", "du", "des", "la", "le", "les", "d", "l", "et", "bis", "ter", "quater", "b", "t", "a", "c",
               "f", "st", "ste", "saint", "sainte", "street", "road", "rd", "drive", "dr", "lane", "ln", "suite", "unit", "apt",
               "floor", "nagar", "marg", "way", "court", "ct", "highway", "hwy", "parkway", "pkwy", "circle", "cir", "the", "of",
               "h", "hno", "house", "plot", "door", "block", "sector", "main", "cross", "contour"}
STREET_WORD = {"rue", "avenue", "av", "ave", "bd", "boulevard", "blvd", "allee", "impasse", "chemin", "route", "rte", "place",
               "quai", "square", "cours", "passage", "street", "road", "rd", "drive", "lane", "ln", "way", "marg", "highway",
               "parkway", "court", "circle", "contour", "esplanade", "promenade", "sentier"}
UNIT_RE = re.compile(r"\b(?:suite|ste|unit|apt|apartment|appt|app|fl|floor|bureau|bat|batiment|etage|room|rm|office|flat|bldg|building"
                     r"|shop|plot|door|h\.?\s*no|house)"
                     r"\.?\s*(?:no\.?\s*)?#?\s*[a-z]?\d+[a-z]?\b|#\s*\d+[a-z]?\b")
ABBR = {("ste", "societe"), ("ets", "etablissements"), ("ets", "etablissement"), ("cie", "compagnie"), ("assoc", "association"),
        ("asso", "association"), ("st", "saint"), ("ste", "sainte"), ("frs", "freres"), ("gpe", "groupe"), ("grpe", "groupe")}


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


def find(name, owner_slug):
    """Unique input path of file `name` inside the mounted input `owner_slug`."""
    h = sorted(p for p in set(glob.glob(f"{INP}/**/{name}", recursive=True)) if f"/{owner_slug}/" in p)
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


def fold(s):
    """Accent-stripped lower case."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(ch))


TOK = re.compile(r"[^\W_]+")


# ------------------------------------------------------------------------------------------------ address parsing
def parse_addr(a):
    """(hn, sk, unit, exact_key, comps_key, loc_comps, postcodes) of an address; sk = sorted street-name tokens."""
    if not a or not a.strip():
        return None, "", "", "", "", [], ""
    f = fold(a)
    units = sorted(re.sub(r"[^a-z0-9]", "", u) for u in UNIT_RE.findall(f))
    g = UNIT_RE.sub(" ", f)
    comps = [" ".join(TOK.findall(c)) for c in g.split(",")]
    comps = [c for c in comps if c]
    exact_key = " ".join(TOK.findall(f))
    comps_key = "|".join(sorted(" ".join(TOK.findall(c)) for c in f.split(",") if TOK.findall(c)))
    street_i = None
    for i, c in enumerate(comps):                          # a numbered component with a real street word
        t = c.split()
        if any(ch.isdigit() for ch in c) and any(x.isalpha() and len(x) >= 3 and x not in STREET_TYPE for x in t):
            if all(re.fullmatch(r"\d{5,6}", x) or not any(ch.isdigit() for ch in x) for x in t) and not (set(t) & STREET_WORD):
                continue                                   # "44100 nantes": postcode + city
            street_i = i; break
    if street_i is None:
        for i, c in enumerate(comps):                      # a street without a number ("square des tuileries")
            if set(c.split()) & STREET_WORD:
                street_i = i; break
    hn, sk = None, ""
    if street_i is not None:
        sc = comps[street_i]
        m = re.search(r"\d+", sc)
        if m and not re.fullmatch(r"\d{5,6}", m.group(0)):
            hn = m.group(0).lstrip("0") or "0"
        sk = " ".join(sorted(x for x in sc.split() if x not in STREET_TYPE and not any(ch.isdigit() for ch in x) and len(x) >= 3))
    pcs, loc = [], []
    for i, c in enumerate(comps):
        if i == street_i:
            continue
        pcs += re.findall(r"\b\d{5,6}\b", c)
        lc = " ".join(x for x in c.split() if not any(ch.isdigit() for ch in x))
        if lc:
            loc.append(lc)
    return hn, sk, ",".join(units), exact_key, comps_key, loc, ",".join(sorted(pcs))


def name_core(n):
    """Folded tokens with dotted legal forms collapsed; core = tokens minus legal forms / stopwords."""
    f = fold(n or "")
    f = re.sub(r"\bs\s*\.?\s*a\s*\.?\s*r\s*\.?\s*l\b", "sarl", f)
    f = re.sub(r"\bs\s*\.\s*a\s*\.\s*s\s*\.?\s*u\b", "sasu", f)
    f = re.sub(r"\bs\s*\.\s*a\s*\.\s*s\b", "sas", f)
    f = re.sub(r"\be\s*\.\s*u\s*\.\s*r\s*\.\s*l\b", "eurl", f)
    t = TOK.findall(f)
    return t, [x for x in t if x not in STOP]


def prep(df, region):
    """Parsed address / name keys for one source frame (entity_id, business_name, business_address, country)."""
    df = df.with_columns(pl.col("business_name").fill_null(""), pl.col("business_address").fill_null(""), pl.col("country").fill_null(""))
    ids, names, addrs, ctry = (df[c].to_list() for c in ("entity_id", "business_name", "business_address", "country"))
    cols = {k: [] for k in ("hn", "sk", "unit", "ek", "ck", "city", "pc", "corekey")}
    for n, a, c in zip(names, addrs, ctry):
        hn, sk, unit, ek, ck, loc, pc = parse_addr(a or "")
        reg = region.get(c, set())
        cols["hn"].append(hn); cols["sk"].append(sk); cols["unit"].append(unit); cols["ek"].append(ek); cols["ck"].append(ck)
        cols["city"].append(sorted({x for x in loc if x not in reg})); cols["pc"].append(pc)
        cols["corekey"].append(" ".join(sorted(name_core(n)[1])))
    return pl.DataFrame({"id": ids, "name": names, "addr": addrs, "country": ctry, **cols},
                        schema_overrides={"city": pl.List(pl.String)})


def regions(s1):
    """Per country, locality components that co-occur with >= 4 distinct frequent components (regions / states /
    departments), learnt from S1 addresses; the remaining components are the city-level ones."""
    rows = []
    for e, a, c in zip(s1["entity_id"].to_list(), s1["business_address"].to_list(), s1["country"].to_list()):
        for x in set(parse_addr(a or "")[5]):
            rows.append((e, c, x))
    d = pl.DataFrame(rows, schema=["e", "country", "comp"], orient="row")
    freq = d.group_by("country", "comp").len().filter(pl.col("len") >= 20).select("country", "comp")
    co = (d.join(d.join(freq, on=["country", "comp"]).rename({"comp": "o"}), on=["e", "country"])
          .filter(pl.col("comp") != pl.col("o")).group_by("country", "comp").agg(pl.col("o").n_unique().alias("nco")))
    reg = co.filter(pl.col("nco") >= 4)
    out = {}
    for c, comp in reg.select("country", "comp").iter_rows():
        out.setdefault(c, set()).add(comp)
    M.setdefault("regions", {}).update({c: sorted(v)[:60] for c, v in out.items()})
    return out


# ------------------------------------------------------------------------------------------------ name relation
def is_abbr(a, b):
    """a is an abbreviation of b (ste~societe, ets~etablissements, assoc~association): same first letter, subsequence."""
    if (a, b) in ABBR:
        return True
    if len(a) >= len(b) or a[:1] != b[:1] or len(a) > max(5, len(b) - 2):
        return False
    it = iter(b)
    return all(ch in it for ch in a)


def name_rel(n1, n2):
    """Relation of the record name n2 to the S1 name n1."""
    r1, r2 = "".join(TOK.findall((n1 or "").lower())), "".join(TOK.findall((n2 or "").lower()))
    if r1 == r2:
        return "same"
    if fold(r1) == fold(r2):
        return "accent"
    t1, c1 = name_core(n1); t2, c2 = name_core(n2)
    if c1 == c2:
        return "legal_only" if {x for x in t1 if x in LEGAL} != {x for x in t2 if x in LEGAL} else "same"
    if sorted(c1) == sorted(c2):
        return "reorder"
    if c1 and len(c1) == len(c2):
        for a1, a2 in ((c1, c2), (sorted(c1), sorted(c2))):
            kinds = []
            for x, y in zip(a1, a2):
                if x == y:
                    continue
                if min(len(x), len(y)) >= 3 and Levenshtein.distance(x, y) == 1:
                    kinds.append("t")
                elif is_abbr(x, y) or is_abbr(y, x):
                    kinds.append("a")
                else:
                    kinds.append("x")
            if kinds and "x" not in kinds:
                return "abbrev" if "a" in kinds else "typo1"
    m1, m2 = {}, {}
    for x in c1: m1[x] = m1.get(x, 0) + 1
    for x in c2: m2[x] = m2.get(x, 0) + 1
    if c2 and all(m1.get(k, 0) >= v for k, v in m2.items()):
        return "dropped"
    if c1 and all(m2.get(k, 0) >= v for k, v in m1.items()):
        added = {k for k, v in m2.items() if v > m1.get(k, 0)}
        return "added_suffix" if added <= SUF else "added_other"
    return "other"


# ------------------------------------------------------------------------------------------------ unique best S1
def unique_pairs(s1, rec):
    """(s1, m, arel) for every record whose best S1 address match is unique, with the address relation."""
    s1k = s1.filter(pl.col("hn").is_not_null() & (pl.col("sk") != ""))
    ka = s1k.group_by("country", "hn", "sk").agg(pl.len().alias("n"), pl.col("id").first().alias("s1"))
    ra = rec.filter(pl.col("hn").is_not_null() & (pl.col("sk") != "")).join(ka, on=["country", "hn", "sk"])
    pa = ra.filter(pl.col("n") == 1).select(pl.col("id").alias("m"), "s1").with_columns(pl.lit("A").alias("path"))
    taken = ra.select(pl.col("id").alias("m"))
    # BC: street + city
    s1c = s1.filter(pl.col("sk") != "").explode("city").filter(pl.col("city").is_not_null())
    kbc = s1c.group_by("country", "sk", "city").agg(pl.col("id").n_unique().alias("n"), pl.col("id").first().alias("s1"))
    rbc = (rec.filter(pl.col("sk") != "").join(taken.rename({"m": "id"}), on="id", how="anti").explode("city")
           .filter(pl.col("city").is_not_null()).join(kbc, on=["country", "sk", "city"]))
    pbc = (rbc.group_by("id").agg(pl.col("n").max().alias("nmax"), pl.col("s1").n_unique().alias("ns"), pl.col("s1").first())
           .filter((pl.col("nmax") == 1) & (pl.col("ns") == 1)).select(pl.col("id").alias("m"), "s1").with_columns(pl.lit("BC").alias("path")))
    # D: no street component; city + name core
    s1d = s1.filter(pl.col("corekey") != "").explode("city").filter(pl.col("city").is_not_null())
    kd = s1d.group_by("country", "city", "corekey").agg(pl.col("id").n_unique().alias("n"), pl.col("id").first().alias("s1"))
    rd = (rec.filter((pl.col("sk") == "") & (pl.col("ek") != "") & (pl.col("corekey") != "")).explode("city")
          .filter(pl.col("city").is_not_null()).join(kd, on=["country", "city", "corekey"]))
    pd_ = (rd.group_by("id").agg(pl.col("n").max().alias("nmax"), pl.col("s1").n_unique().alias("ns"), pl.col("s1").first())
           .filter((pl.col("nmax") == 1) & (pl.col("ns") == 1)).select(pl.col("id").alias("m"), "s1").with_columns(pl.lit("D").alias("path")))
    p = pl.concat([pa, pbc, pd_])
    a = s1.select(pl.col("id").alias("s1"), pl.col("name").alias("n1"), pl.col("addr").alias("a1"), pl.col("hn").alias("hn1"),
                  pl.col("sk").alias("sk1"), pl.col("unit").alias("u1"), pl.col("ek").alias("ek1"), pl.col("ck").alias("ck1"),
                  pl.col("city").alias("city1"), "country")
    b = rec.select(pl.col("id").alias("m"), pl.col("name").alias("n2"), pl.col("addr").alias("a2"), pl.col("hn").alias("hn2"),
                   pl.col("unit").alias("u2"), pl.col("ek").alias("ek2"), pl.col("ck").alias("ck2"), pl.col("city").alias("city2"))
    p = p.join(a, on="s1").join(b, on="m")
    inter = pl.col("city1").list.set_intersection(pl.col("city2")).list.len()
    both = (pl.col("city1").list.len() > 0) & (pl.col("city2").list.len() > 0)
    p = p.with_columns(pl.when(inter > 0).then(pl.lit("same")).when(both).then(pl.lit("diff")).otherwise(pl.lit("unknown")).alias("cityrel"))
    arel = (pl.when(pl.col("path") == "A").then(
                pl.when(pl.col("ek1") == pl.col("ek2")).then(pl.lit("exact"))
                .when(pl.col("ck1") == pl.col("ck2")).then(pl.lit("reordered"))
                .when(pl.col("cityrel") == "diff").then(pl.lit("diff_city"))
                .when(pl.col("u1") != pl.col("u2")).then(pl.lit("unit"))
                .otherwise(pl.lit("hnsk_other")))
            .when(pl.col("path") == "BC").then(
                pl.when(pl.col("hn1").is_not_null() & pl.col("hn2").is_null()).then(pl.lit("hn_missing_rec"))
                .when(pl.col("hn1").is_null() & pl.col("hn2").is_not_null()).then(pl.lit("hn_only_rec"))
                .when(pl.col("hn1").is_not_null()).then(pl.lit("hn_changed")).otherwise(pl.lit("hn_none")))
            .otherwise(pl.lit("city_only")))
    p = p.with_columns(arel.alias("arel"))
    nn = p.select("n1", "n2").unique()
    nn = nn.with_columns(pl.Series("nrel", [name_rel(x, y) for x, y in nn.iter_rows()], dtype=pl.String))
    return p.join(nn, on=["n1", "n2"], how="left")


def census_side(split, dd_split, owned):
    """Unique-best-S1 pairs for one split with `y` = labelled match (train) or claimed by that S1 (test)."""
    s1raw = read_src(f"{dd_split}/{split}_source1.tsv")
    reg = regions(s1raw)
    log(split, "regions", {c: len(v) for c, v in reg.items()})
    s1 = prep(s1raw, reg); del s1raw
    rec = prep(pl.concat([read_src(f"{dd_split}/{split}_source{k}.tsv") for k in (2, 3)]), reg)
    log(split, "prepared S1", s1.height, "records", rec.height)
    M.setdefault("parse", {})[split] = {
        c: {"S1": g.height, "S1_hn": g.filter(pl.col("hn").is_not_null()).height, "S1_sk": g.filter(pl.col("sk") != "").height,
            "S1_city": g.filter(pl.col("city").list.len() > 0).height} for (c,), g in s1.group_by("country")}
    p = unique_pairs(s1, rec)
    p = p.join(owned.with_columns(pl.lit(1).alias("y")), on=["s1", "m"], how="left").with_columns(pl.col("y").fill_null(0))
    log(split, "unique-best-S1 pairs", p.height, p.group_by("country").len().rows())
    return p


def main():
    """Census on train and test, flags, examples, adds, delta file."""
    dd = find("train_ground_truth.tsv", "ml-challenge").rsplit("/", 2)[0]
    base_path, cand_path = find(BASE, "ber-france-v2"), find(CANDS, "ber-france-v2")
    gt = read_lists(f"{dd}/train/train_ground_truth.tsv", "matched_entity_ids").unique()
    tr = census_side("train", f"{dd}/train", gt)
    del gt
    base = read_lists(base_path, "matched_entity_ids").unique()
    te = census_side("test", f"{dd}/test", base)
    claimed_any = base.select("m").unique().with_columns(pl.lit(1).alias("claimed_any"))
    cand = read_lists(cand_path, "candidate_entity_ids").unique().with_columns(pl.lit(1).alias("cand"))
    te = te.join(claimed_any, on="m", how="left").join(cand, on=["s1", "m"], how="left").with_columns(
        pl.col("claimed_any").fill_null(0), pl.col("cand").fill_null(0))
    tr.select("country", "arel", "nrel", "y").write_parquet(f"{W}/train_cells.parquet")
    # census table
    trs = tr.group_by("arel", "nrel", "country").agg(pl.len().alias("n"), pl.col("y").mean().alias("rate"))
    tes = te.group_by("arel", "nrel", "country").agg(pl.len().alias("n"), pl.col("y").mean().alias("rate"),
                                                     (1 - pl.col("claimed_any")).sum().alias("uncl"),
                                                     ((1 - pl.col("claimed_any")) * pl.col("cand")).sum().alias("uncl_cand"),
                                                     ((1 - pl.col("claimed_any")) * (pl.col("cityrel") == "same")).sum().alias("uncl_samecity"))
    cells = te.select("arel", "nrel").unique().vstack(tr.select("arel", "nrel").unique()).unique().sort("arel", "nrel")
    rows = []
    for ar, nr in cells.iter_rows():
        r = {"arel": ar, "nrel": nr}
        for c, tag in (("US", "us"), ("India", "in")):
            x = trs.filter((pl.col("arel") == ar) & (pl.col("nrel") == nr) & (pl.col("country") == c))
            r[f"tr_{tag}_n"] = int(x["n"][0]) if x.height else 0
            r[f"tr_{tag}"] = round(float(x["rate"][0]), 4) if x.height else None
        for c, tag in (("US", "us"), ("India", "in"), ("France", "fr")):
            x = tes.filter((pl.col("arel") == ar) & (pl.col("nrel") == nr) & (pl.col("country") == c))
            r[f"te_{tag}_n"] = int(x["n"][0]) if x.height else 0
            r[f"te_{tag}"] = round(float(x["rate"][0]), 4) if x.height else None
            if c == "France":
                r["fr_uncl"] = int(x["uncl"][0]) if x.height else 0
                r["fr_uncl_cand"] = int(x["uncl_cand"][0]) if x.height else 0
                r["fr_uncl_samecity"] = int(x["uncl_samecity"][0]) if x.height else 0
        ok = lambda v: v is not None
        r["flag"] = bool(ok(r["tr_us"]) and ok(r["tr_in"]) and ok(r["te_us"]) and ok(r["te_in"]) and ok(r["te_fr"])
                         and r["tr_us_n"] >= 200 and r["tr_in_n"] >= 200
                         and r["tr_us"] >= TRAIN_MIN and r["tr_in"] >= TRAIN_MIN
                         and abs(r["te_us"] - r["tr_us"]) <= TEST_TOL and abs(r["te_in"] - r["tr_in"]) <= TEST_TOL
                         and r["te_fr"] <= (r["te_us"] + r["te_in"]) / 2 - FR_GAP and r["fr_uncl_samecity"] >= FR_MIN_UNCL)
        rows.append(r)
    tab = pl.DataFrame(rows)
    tab.write_csv(f"{W}/census.csv")
    with open(f"{W}/census.md", "w") as f:
        hdr = list(tab.columns)
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in tab.iter_rows():
            f.write("| " + " | ".join("" if v is None else str(v) for v in r) + " |\n")
    M["cells"] = tab.height
    flagged = tab.filter(pl.col("flag"))
    M["flagged"] = flagged.to_dicts()
    log("census cells", tab.height, "flagged", flagged.height, flagged.select("arel", "nrel", "tr_us", "tr_in", "te_us", "te_in", "te_fr", "fr_uncl_samecity").rows())
    # near misses: France gap cells that fail one condition (for the handoff)
    near = tab.filter(pl.col("te_fr").is_not_null() & (pl.col("fr_uncl") >= 300) & ~pl.col("flag")).sort("fr_uncl", descending=True)
    M["near_misses_top"] = near.head(40).to_dicts()
    dump()
    # adds + examples
    fr = te.filter(pl.col("country") == "France")
    adds = fr.join(flagged.select("arel", "nrel"), on=["arel", "nrel"]).filter(
        (pl.col("claimed_any") == 0) & (pl.col("cityrel") == "same"))
    assert adds.select("m").n_unique() == adds.height
    ex = open(f"{W}/examples.md", "w")
    stats = {}
    for ar, nr in flagged.select("arel", "nrel").iter_rows():
        g = adds.filter((pl.col("arel") == ar) & (pl.col("nrel") == nr))
        t = flagged.filter((pl.col("arel") == ar) & (pl.col("nrel") == nr)).to_dicts()[0]
        prec = min(t["tr_us"], t["tr_in"])
        stats[f"{ar} x {nr}"] = {"adds": g.height, "ever_candidates": int(g["cand"].sum()), "census_precision_min": prec,
                                 "exp_gain_prec_x_scale": round(g.height * prec * 1e-7, 6),
                                 "exp_gain_net_correct_minus_wrong": round(g.height * (2 * prec - 1) * 1e-7, 6)}
        ex.write(f"\n## {ar} x {nr}: {g.height} adds (ever candidates {int(g['cand'].sum())}); train US {t['tr_us']} India {t['tr_in']}; "
                 f"test claim US {t['te_us']} India {t['te_in']} France {t['te_fr']}\n\n| S1 name | record name | S1 address | record address |\n|---|---|---|---|\n")
        for n1, n2, a1, a2 in g.sample(min(30, g.height), seed=0).select("n1", "n2", "a1", "a2").iter_rows():
            ex.write(f"| {n1} | {n2} | {a1} | {a2 or ''} |\n")
    # examples for the top near-miss France cells too (context for the handoff)
    for d in M["near_misses_top"][:8]:
        g = fr.filter((pl.col("arel") == d["arel"]) & (pl.col("nrel") == d["nrel"]) & (pl.col("claimed_any") == 0))
        ex.write(f"\n## (not flagged) {d['arel']} x {d['nrel']}: France unclaimed {g.height}; train US {d['tr_us']} India {d['tr_in']}; "
                 f"test US {d['te_us']} India {d['te_in']} France {d['te_fr']}\n\n| S1 name | record name | S1 address | record address |\n|---|---|---|---|\n")
        for n1, n2, a1, a2 in g.sample(min(12, g.height), seed=0).select("n1", "n2", "a1", "a2").iter_rows():
            ex.write(f"| {n1} | {n2} | {a1} | {a2 or ''} |\n")
    ex.close()
    M["adds"] = {"total": adds.height, "per_cell": stats,
                 "exp_gain_total_prec_x_scale": round(sum(v["exp_gain_prec_x_scale"] for v in stats.values()), 6),
                 "exp_gain_total_net": round(sum(v["exp_gain_net_correct_minus_wrong"] for v in stats.values()), 6)}
    adds.select("s1", "m", "arel", "nrel", "cand", "n1", "n2", "a1", "a2").write_parquet(f"{W}/adds.parquet")
    log("adds", M["adds"]); dump()
    # delta file: France rows of v11 + adds; every other line = v11 bytes
    t1 = read_src(f"{dd}/test/test_source1.tsv")
    frset = set(t1.filter(pl.col("country") == "France")["entity_id"].to_list())
    assert set(adds["s1"].to_list()) <= frset
    add_d = {}
    for s, m in adds.select("s1", "m").iter_rows():
        add_d.setdefault(s, []).append(m)
    for src, dst in ((base_path, OUT_M), (cand_path, OUT_C)):
        raw = open(src, encoding="utf-8", newline="").readlines()
        with open(f"{W}/{dst}", "w", encoding="utf-8", newline="") as f:
            for i, l in enumerate(raw):
                s = l.split("\t", 1)[0]
                if i == 0 or s not in add_d:
                    f.write(l); continue
                parts = l.rstrip("\r\n").split("\t")
                ms = [x for x in (parts[1].split(",") if len(parts) > 1 else []) if x]
                ms += [x for x in add_d[s] if x not in ms]
                f.write(f"{s}\t{','.join(ms)}\n")
    rawb = open(base_path, encoding="utf-8", newline="").readlines()
    newl = open(f"{W}/{OUT_M}", encoding="utf-8", newline="").readlines()
    usin_ident = len(newl) == len(rawb) and all(a == b for a, b in zip(rawb, newl) if a.split("\t", 1)[0] not in frset)
    val = find("validate_submission.py", "ml-challenge")
    rc = subprocess.run(f"python3 {val} --matching {W}/{OUT_M} --candidate {W}/{OUT_C} --test-dir {dd}/test --check-ids",
                        shell=True, capture_output=True, text=True)
    new = read_lists(f"{W}/{OUT_M}", "matched_entity_ids")
    bfr = base.filter(pl.col("s1").is_in(list(frset)))
    nfr = new.filter(pl.col("s1").is_in(list(frset)))
    rep = {"France_pairs_added_vs_v11": nfr.join(bfr, on=["s1", "m"], how="anti").height,
           "France_pairs_removed_vs_v11": bfr.join(nfr, on=["s1", "m"], how="anti").height,
           "France_S1_changed": nfr.join(bfr, on=["s1", "m"], how="anti").select("s1").n_unique(),
           "records_on_two_S1_all": new.group_by("m").len().filter(pl.col("len") > 1).height,
           "records_on_two_S1_base": base.group_by("m").len().filter(pl.col("len") > 1).height,
           "US_India_rows_byte_identical_to_v11": usin_ident, "validator": "PASS" if rc.returncode == 0 else "FAIL",
           "validator_tail": (rc.stdout + rc.stderr)[-600:], "France_matches_per_S1_before": round(bfr.height / len(frset), 4),
           "France_matches_per_S1_after": round(nfr.height / len(frset), 4)}
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1)
    M["files"] = rep
    log("files", rep)
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        dump(); log("DONE", M["status"])
