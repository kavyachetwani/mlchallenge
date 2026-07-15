"""syn-gen-fr (STEP 4, CPU): France vocabulary (label-free), France noise model, synthetic France + US + India pairs,
realism check, and the France TEST pair lists the new cross-encoder must score.

France noise model = noise_model_USIN (US + India labels) with:
  - label-free France adaptation on France test rank-1 pairs (address component drop/swap/reorder, empty address,
    house-number FORMATS, case, double space, web form), exactly as in the stand-in recipe that passed;
  - measured France values (notes/france_noise_profile.md, label-free test analysis): house-number change on
    matches 1.1% total (shift + truncation; US/India ~12-24%), and the French noise-suffix operation
    (fils, cie, services, groupe, developpement, associes, frs; usually one S1 word dropped + suffix added,
    about 0.17 per S1 in total);
  - decoy words measured to shift the house number (centre, service, federation, compagnie) forced into the decoy
    list; everything else comes from the mined French vocabulary with France thresholds on the house-number
    co-occurrence share (decoy >= 0.30, match noise <= 0.02, in between = ambiguous, used by neither).
  - French street-type abbreviations from fr_dictionary.py (general knowledge, match noise only).
Anti-shortcut: synthetic US and India from the same code (USIN model adapted to each country, own vocabularies).
Test pair lists (no labels exist): dec-test3 France band p in [0.003, 0.9995), P_HN_A's added suffix pairs, and
every France pair of the base file with a changed house number (P_HN_A dropped those below blend 0.998).
Outputs: synthetic_fr.parquet (s1, a, b, y, op, gen), fr_score_pairs.parquet (s1, m, a, b, p, flags),
val_band_text.parquet (base2's US/India validation band with text), vocab_France.json, noise_model_France.json,
word_classes.json, realism.json, gen_samples.txt, progress.log, metrics.json.
"""
import glob, json, random, resource, time, traceback
from collections import Counter

import numpy as np
import polars as pl
from rapidfuzz import fuzz

import fr_dictionary
from generate import Generator
from learn import AddrStats, NameStats
from mine import mine_pairs, pools
from script import mine_script
from textops import case_class, fold, house_number, split_addr, toks

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
N_S1 = {"France": 45_000, "US": 8_000, "India": 8_000}
BAND = (0.003, 0.9995)
SUFFIX = [  # measured per France S1 (profile); surface forms = general French knowledge
    ("fils", 0.039, ["& Fils", "Et Fils"]), ("cie", 0.034, ["& Cie", "Et Cie"]), ("services", 0.034, ["Services"]),
    ("groupe", 0.017, ["Groupe"]), ("developpement", 0.016, ["Développement", "Developpement"]),
    ("associes", 0.015, ["& Associés", "Et Associés", "Associes"]), ("frs", 0.0035, ["Frs", "& Frères"])]
FORCE_DEC = ["centre", "service", "federation", "compagnie"]
AMBIG = ["france", "club", "ecole", "comite", "amicale", "amis", "parents", "union", "primaire", "loisirs", "sportive",
         "fetes", "college", "lycee", "maison", "distribution"]
HN_MATCH_CHANGE = 0.011


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(p):
    """Unique input path for a recursive glob."""
    h = sorted(set(glob.glob(f"/kaggle/input/**/{p}", recursive=True))); assert len(h) == 1, (p, h); return h[0]


def is_val(c):
    """His validation split (dec recipe)."""
    return (pl.col(c).hash(11) % 1000).is_between(450, 899) & ((pl.col(c).hash(13) % 10) == 0)


def draw(dist, rng):
    """Integer draw from a {k: p} dict."""
    ks = list(dist); return int(rng.choices(ks, [dist[k] for k in ks])[0])


def load_split(split):
    """s1n / s23n text with row indices and the reverse-dense rank-1 table of a split."""
    s1 = pl.read_parquet(find(f"ber-block-{split}/work/{split}_s1n.parquet"),
                         columns=["entity_id", "business_name", "business_address", "country"]).with_row_index("qi")
    s23 = pl.read_parquet(find(f"ber-block-{split}/work/{split}_s23n.parquet"),
                          columns=["entity_id", "business_name", "business_address", "country", "src"]).with_row_index("ci")
    rev = pl.scan_parquet(find(f"ber-dense2/work/{split}_dense_rev.parquet")).filter(pl.col("rdense_rank") == 1).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32)).collect()
    log(split, "S1", s1.height, "S23", s23.height, "rank-1 pairs", rev.height)
    return s1, s23, rev


def rank1_pairs(T, s1, s23, rev, n, seed):
    """Unlabelled pool records of country T with their reverse-dense rank-1 S1."""
    p = (rev.join(s23.filter(pl.col("country") == T).select("ci", "src", pl.col("business_name").alias("c_name"),
                                                            pl.col("business_address").alias("c_addr")), on="ci")
         .join(s1.select("qi", pl.col("business_name").alias("s1_name"), pl.col("business_address").alias("s1_addr")), on="qi"))
    return p.sample(min(n, p.height), seed=seed).with_columns(pl.col(c).fill_null("") for c in ["c_name", "c_addr", "s1_name", "s1_addr"])


def norm(col):
    """NFKD, drop marks, lowercase, non-alphanumerics -> space (sh-hn's normalisation)."""
    return (pl.col(col).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())


def best_pairs(T, s1, s23, split, n, seed):
    """Pool records of country T paired with their BEST S1 among the reverse-dense top 5 (name token-set + address
    token-sort, sh-hn's pairing; no labels). Rank-1 alone is often a sibling S1 in France's compressed neighbourhoods."""
    from rapidfuzz import process
    rev5 = pl.scan_parquet(find(f"ber-dense2/work/{split}_dense_rev.parquet")).filter(pl.col("rdense_rank") <= 5).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32)).collect()
    pool = s23.filter(pl.col("country") == T).select("ci", "src", pl.col("business_name").alias("c_name"), pl.col("business_address").alias("c_addr"))
    p = (rev5.join(pool, on="ci").join(s1.select("qi", pl.col("business_name").alias("s1_name"), pl.col("business_address").alias("s1_addr")), on="qi")
         .with_columns(pl.col(c).fill_null("") for c in ["c_name", "c_addr", "s1_name", "s1_addr"])
         .with_columns(norm("c_name").alias("cn"), norm("s1_name").alias("sn"), norm("c_addr").alias("ca"), norm("s1_addr").alias("sa")))
    log(T, "top-5 candidate pairs", p.height, "pool records", p["ci"].n_unique())
    rn = process.cpdist(p["sn"].to_list(), p["cn"].to_list(), scorer=fuzz.token_set_ratio, workers=-1)
    ra = process.cpdist(p["sa"].to_list(), p["ca"].to_list(), scorer=fuzz.token_sort_ratio, workers=-1)
    p = p.with_columns(pl.Series("sc", np.asarray(rn, dtype=np.float32) + np.asarray(ra, dtype=np.float32)))
    b = p.sort("sc", descending=True).group_by("ci").first().drop("cn", "sn", "ca", "sa")
    log(T, "best-of-top-5 pairs", b.height, "share where best != rank 1: n/a (rank not kept)")
    return b.sample(min(n, b.height), seed=seed)


def df_folded(names):
    """Document frequency of folded tokens over a name column."""
    t = (pl.DataFrame({"n": names}).with_row_index("i").with_columns(pl.col("n").fill_null("").str.to_lowercase()
         .str.extract_all(r"[^\W_]+").alias("t")).select("i", "t").explode("t").drop_nulls().unique())
    df = Counter()
    for w, c in t.group_by("t").len().iter_rows():
        df[fold(w)] += c
    return df


def mine_france(s1, s23, rev, cutoff):
    """France vocabulary from France TEST records only (no labels)."""
    p = best_pairs("France", s1, s23, "test", 400_000, 11)
    names = pl.concat([s1.filter(pl.col("country") == "France")["business_name"], s23.filter(pl.col("country") == "France")["business_name"]])
    df = df_folded(names)
    s1F = s1.filter(pl.col("country") == "France")
    pl_ = pools(list(zip(s1F["business_name"].fill_null(""), s1F["business_address"].fill_null(""))))
    v = mine_pairs(zip(p["s1_name"], p["s1_addr"], p["c_name"], p["c_addr"]), set(), cutoff, 5, df)
    v.update(pl_)
    # legal suffixes restricted to general-knowledge French legal forms (match noise; mined runs also held first names)
    fl = {x.lower().replace(".", "") for x in fr_dictionary.LEGAL_FORMS}
    v["legal_tokens"] = [x for x in v["legal_tokens"] if x.replace(".", "") in fl]
    v["legal_runs"] = [r for r in v["legal_runs"] if all(fold(x).strip(".,()").replace(".", "") in fl for x in r[0].split())]
    log("France legal tokens", v["legal_tokens"], "runs", v["legal_runs"][:10])
    log("France mined: pairs kept", v["pairs_kept"], "added", len(v["added"]), "swaps", len(v["swaps"]), "legal", v["legal_tokens"])
    log("France TOP 50 ADDED [word, n, n_same_hn, n_diff_hn]:", v["added"][:50])
    log("France TOP 50 SWAPS:", v["swaps"][:50])
    log("France TOP 20 ADDR ABBREV:", v["addr_abbrev"][:20], "LEGAL RUNS:", v["legal_runs"][:15])
    return v, p


def adapt(model, T, pairs, cutoff):
    """Copy of the model with T's generic noise rates re-estimated on T's rank-1 pairs (no labels)."""
    import copy
    m = copy.deepcopy(model)
    ns, ad = {"S2": NameStats(), "S3": NameStats()}, {"S2": AddrStats(), "S3": AddrStats()}
    kept = 0
    for r in pairs.head(120_000).iter_rows(named=True):
        if fuzz.token_set_ratio(" ".join(toks(r["s1_name"])), " ".join(toks(r["c_name"]))) < cutoff:
            continue
        key = "S" + str(r["src"])[-1]
        ns[key].add(r["s1_name"], r["c_name"]); ad[key].add(r["s1_addr"], r["c_addr"]); kept += 1
    for src in ("S2", "S3"):
        a_t, n_t = ad[src].to_dict(), ns[src].to_dict()
        for key in (src, src + "_decoy"):
            a = m["addr"][key]
            a["ncomp_delta"] = a_t["ncomp_delta"]; a["case"] = a_t["case"]
            for k in ("comp_swap", "comp_add", "comp_reorder", "empty"):
                a["pair_rates"][k] = a_t["pair_rates"].get(k, 0.0)
            keep = {e: a["hn"].get(e, 0.0) for e in ("shifted", "truncated")}
            rest = {e: p for e, p in a_t["hn"].items() if e not in keep}
            z = sum(rest.values()) or 1
            a["hn"] = {**{e: p * (1 - sum(keep.values())) / z for e, p in rest.items()}, **keep}
            junk = [x for x in a_t["junk_components"] if any(ch.isalpha() for ch in x[0].replace("<N>", ""))]
            if junk:
                a["junk_components"] = junk
            nm = m["name"][key]; nm["case"] = n_t["case"]
            for k in ("double_space", "web", "hyphen_join", "dup_token"):
                nm["pair_rates"][k] = n_t["pair_rates"].get(k, 0.0)
        log(T, src, "adapted addr", {"ncomp_delta": m["addr"][src]["ncomp_delta"], "case": m["addr"][src]["case"],
            "hn": {k: round(v, 4) for k, v in m["addr"][src]["hn"].items()},
            "rates": {k: m["addr"][src]["pair_rates"].get(k) for k in ("comp_swap", "comp_add", "comp_reorder", "empty")}},
            "name case", m["name"][src]["case"])
    log(T, "adaptation pairs", kept)
    return m


def france_overrides(m):
    """Measured France values on top of the adapted model: 1.1% house-number change on matches, suffix operation."""
    for src in ("S2", "S3"):
        a = m["addr"][src]; hn = dict(a["hn"])
        ch = hn.get("shifted", 0) + hn.get("truncated", 0)
        f = HN_MATCH_CHANGE / ch if ch else 0
        hn["same"] = hn.get("same", 0) + (1 - f) * ch
        hn["shifted"] = hn.get("shifted", 0) * f; hn["truncated"] = hn.get("truncated", 0) * f
        a["hn"] = hn
        log("France", src, "match hn after override", {k: round(v, 4) for k, v in hn.items()})
    en = sum(max(1, min(4, int(k))) * p for k, p in m["family"]["n_pos"].items())
    m["name_suffix"] = [{"word": w, "forms": f, "p": r / en, "p_drop": 0.8} for w, r, f in SUFFIX]
    log("France suffix op: mean positives per S1", round(en, 3), "per-positive p", {s["word"]: round(s["p"], 5) for s in m["name_suffix"]})
    return m


def generate(T, s1, model, vocab, seed, n, extra_abbrev=None):
    """Synthetic families for n S1 of country T (train S1 outside validation, or all test S1 for France)."""
    rng = random.Random(seed)
    pool = s1.filter(pl.col("country") == T)
    if "val" in pool.columns:
        pool = pool.filter(~pl.col("val"))
    sub = pool.sample(n, seed=seed)
    others = pool["business_name"].sample(50_000, seed=seed + 1).fill_null("").to_list()
    g = Generator(model, vocab, seed=seed, extra_abbrev=extra_abbrev)
    log(T, "decoy words", len(g.dec_words), g.dec_words[:20], "| match-noise words", g.match_words[:20], "| legal runs", g.legal_runs[:10])
    rows, ops = [], Counter()
    fam = model["family"]
    for r in sub.iter_rows(named=True):
        nm, ad = r["business_name"] or "", r["business_address"] or ""
        for bn, ba, y, op in g.family(nm, ad, max(1, min(4, draw(fam["n_pos"], rng))), 2 * draw(fam["n_dec"], rng), others, fam["p_s2"]):
            sf = [s["word"] for s in g.suffixes if any(x.lower() in bn.lower() for x in s["forms"]) and not any(x.lower() in nm.lower() for x in s["forms"])]
            op2 = op + ("+suffix_" + sf[0] if (y == 1 and sf) else "")
            rows.append((r["entity_id"], f"{nm} | {ad}", f"{bn} | {ba}", y, op2, T, nm, ad, bn, ba)); ops[op2] += 1
    df = pl.DataFrame(rows, schema=["s1", "a", "b", "y", "op", "gen", "an", "aa", "bn", "ba"], orient="row").unique(["s1", "b"], keep="first")
    assert df.select("s1", "b").is_duplicated().sum() == 0
    log(T, "synthetic pairs", df.height, "pos rate", round(df["y"].mean(), 3), "ops", dict(ops.most_common(40)))
    M[f"pairs_{T}"] = df.height; M[f"ops_{T}"] = dict(ops.most_common())
    return df, g


def feats(an, aa, bn, ba):
    """Label-free pairwise features for the realism check."""
    fa, fb = " ".join(toks(an)), " ".join(toks(bn))
    ha, _ = house_number(aa); hb, _ = house_number(ba)
    ta, tb = set(toks(an)), set(toks(bn))
    return [fuzz.ratio(fa, fb), fuzz.token_set_ratio(fa, fb), fuzz.token_set_ratio(" ".join(toks(aa)), " ".join(toks(ba))),
            fuzz.ratio(fold(aa), fold(ba)), float(ha is not None and ha == hb), float(hb is None), len(tb - ta), len(ta - tb),
            len(toks(bn)), len(bn), len(ba), len(split_addr(ba)) - len(split_addr(aa)), float(case_class(bn) == "upper"),
            float(case_class(bn) == "lower"), float(not ba.strip()), bn.count("  ") + ba.count("  "), sum(1 for c in bn + ba if ord(c) > 127)]


FEATS = ["name_ratio", "name_tset", "addr_tset", "addr_ratio", "hn_eq", "hn_missing", "n_added", "n_dropped", "b_ntok",
         "b_name_len", "b_addr_len", "ncomp_delta", "upper", "lower", "addr_empty", "dbl_space", "non_ascii"]


def realism(real_pairs, syn, cutoff):
    """Adversarial AUC real France rank-1 pairs (no labels) vs synthetic France pairs."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    real = [(a, b, c, d) for a, b, c, d in real_pairs.select("s1_name", "s1_addr", "c_name", "c_addr").iter_rows()
            if fuzz.token_set_ratio(" ".join(toks(a)), " ".join(toks(c))) >= cutoff][:30_000]
    fake = list(syn.sample(min(30_000, syn.height), seed=5).select("an", "aa", "bn", "ba").iter_rows())
    X = np.array([feats(*x) for x in real + fake], dtype=np.float32); y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31)
    auc = roc_auc_score(y, cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1])
    clf.fit(X, y)
    pi = permutation_importance(clf, X[::5], y[::5], n_repeats=3, random_state=0, scoring="roc_auc")
    imp = sorted(zip(FEATS, pi.importances_mean.round(4).tolist()), key=lambda t: -t[1])
    means = {f: [round(float(X[y == 0, i].mean()), 3), round(float(X[y == 1, i].mean()), 3)] for i, f in enumerate(FEATS)}
    log("REALISM France adversarial AUC", round(auc, 4), "top", imp[:8]); log("means real/syn", means)
    return {"auc": round(float(auc), 4), "importance": imp, "means": means}


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def hn_norm(col):
    """sh-hn's house number: NFKD, drop marks, lower, first digit run, leading zeros stripped."""
    return (pl.col(col).fill_null("").str.normalize("NFKD").str.replace_all(r"\p{M}", "").str.to_lowercase()
            .str.replace_all(r"[^\p{L}\p{N}]+", " ").str.extract(r"(\d+)", 1).str.strip_chars_start("0"))


def score_pairs(s1t, s23t):
    """France test pairs to score: dec-test3 band, P_HN_A added suffix pairs, base-file pairs with a changed number."""
    fr = s1t.filter(pl.col("country") == "France").select(pl.col("entity_id").alias("s1"))
    sc = pl.read_parquet(find("ber-dec-test3/work/test_scores.parquet"), columns=["s1", "m", "p"]).join(fr, on="s1")
    band = sc.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])).select("s1", "m").with_columns(pl.lit(True).alias("in_band"))
    base = read_lists(find("matching_results_dec_cebase_frv2_frce_fr93.tsv"), "matched_entity_ids")
    pha = read_lists(find("sh-hn/P_HN_A.tsv"), "matched_entity_ids")
    added = pha.join(base, on=["s1", "m"], how="anti").join(fr, on="s1").with_columns(pl.lit(True).alias("suffix_added"))
    dropped = base.join(pha, on=["s1", "m"], how="anti").join(fr, on="s1").with_columns(pl.lit(True).alias("hn_dropped"))
    hs = s1t.select(pl.col("entity_id").alias("s1"), hn_norm("business_address").alias("h1"))
    hp = s23t.select(pl.col("entity_id").alias("m"), hn_norm("business_address").alias("h2"))
    chg = (base.join(fr, on="s1").join(hs, on="s1").join(hp, on="m")
           .filter(pl.col("h1").is_not_null() & pl.col("h2").is_not_null() & (pl.col("h1") != pl.col("h2")))
           .select("s1", "m").with_columns(pl.lit(True).alias("hn_changed")))
    log("France pairs: band", band.height, "| P_HN_A added", added.height, "| P_HN_A dropped", dropped.height,
        "| base France pairs with changed hn", chg.height)
    M["score_lists"] = {"band": band.height, "suffix_added": added.height, "hn_dropped": dropped.height, "hn_changed": chg.height}
    allp = pl.concat([x.select("s1", "m") for x in (band, added, dropped, chg)]).unique()
    for x, c in ((band, "in_band"), (added, "suffix_added"), (dropped, "hn_dropped"), (chg, "hn_changed")):
        allp = allp.join(x, on=["s1", "m"], how="left").with_columns(pl.col(c).fill_null(False))
    allp = allp.join(sc, on=["s1", "m"], how="left")
    txt = lambda df: df.select("entity_id", (pl.col("business_name").fill_null("") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    n0 = allp.height
    allp = allp.join(txt(s1t).rename({"entity_id": "s1", "t": "a"}), on="s1").join(txt(s23t).rename({"entity_id": "m", "t": "b"}), on="m")
    assert allp.height == n0, f"text join lost {n0 - allp.height}"
    assert allp.select("s1", "m").is_duplicated().sum() == 0
    log("France pairs to score (union)", allp.height, "without a dec-test3 p", allp["p"].null_count())
    allp.write_parquet(f"{W}/fr_score_pairs.parquet")


def val_band_text(s1r, s23r):
    """base2's US/India validation band (ber-ce-base2 ce_val: s1, m, y, p, ce) with text, for the safety check."""
    v = pl.read_parquet(find("ber-ce-base2/work/ce_val.parquet"))
    txt = lambda df: df.select("entity_id", (pl.col("business_name").fill_null("") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    n0 = v.height
    v = v.join(txt(s1r).rename({"entity_id": "s1", "t": "a"}), on="s1").join(txt(s23r).rename({"entity_id": "m", "t": "b"}), on="m")
    assert v.height == n0
    v.write_parquet(f"{W}/val_band_text.parquet"); log("val band with text", v.height)


def main():
    """France vocab + model, synthetic France/US/India, realism, test pair lists."""
    cutoff = json.load(open(find("syn-noise/metrics.json"))).get("cutoff", 50)
    usin = json.load(open(find("syn-noise/noise_model_USIN.json")))
    # ---- France (test records, no labels)
    s1t, s23t, revt = load_split("test")
    vfr, pfr = mine_france(s1t, s23t, revt, cutoff)
    mfr = france_overrides(adapt(usin, "France", pfr, 0))
    table, rates = mine_script(zip(pfr["s1_name"], pfr["s1_addr"], pfr["c_name"], pfr["c_addr"]))
    vfr["script"], vfr["script_p"] = table, {"name": 0.0, "addr": 0.0} if not table else {"name": rates["p_name"], "addr": rates["p_addr"]}
    log("France script table", len(table), rates)
    vfr["split"] = {"dec": 0.30, "match": 0.05, "min_n": 30}
    # check the pairing against the measured profile before trusting the mined split
    add = {w: d / max(sm + d, 1) for w, n, sm, d in vfr["added"]}
    chk = {"suffix": {w: round(add[w], 4) for w, _, _ in SUFFIX if w in add}, "decoy": {w: round(add[w], 4) for w in FORCE_DEC if w in add},
           "ambiguous": {w: round(add[w], 4) for w in AMBIG if w in add}}
    sfx = [v for v in chk["suffix"].values()]; dcy = [v for v in chk["decoy"].values()]
    chk["pass"] = bool(sfx and dcy and np.median(sfx) <= 0.05 and np.median(dcy) >= 0.3)
    log("PAIRING CHECK (hn-changed share; profile: suffix <= ~1%, decoy 49-64%)", chk)
    M["pairing_check"] = chk
    if not chk["pass"]:
        # the absolute France thresholds do not reproduce the profile on this pairing, so calibrate them on the
        # profile's own word lists: decoy above the highest known match-suffix share, match noise below the lowest
        known = [v for w, v in chk["suffix"].items() if w != "frs"]
        vfr["split"] = {"dec": min(0.95, round(max(known) + 0.05, 3)), "match": round(min(known) - 0.02, 3), "min_n": 200}
        log("WARNING pairing check failed on absolute thresholds; calibrated split", vfr["split"])
    M["split"] = vfr["split"]
    vfr["force_dec"] = FORCE_DEC; vfr["force_match"] = [w for w, _, _ in SUFFIX] + ["freres", "et", "and"]
    json.dump(vfr, open(f"{W}/vocab_France.json", "w"), ensure_ascii=False); json.dump(mfr, open(f"{W}/noise_model_France.json", "w"), indent=1)
    extra = fr_dictionary.abbreviation_pairs()
    syn_fr, gfr = generate("France", s1t, mfr, vfr, 303, N_S1["France"], extra_abbrev=extra)
    added = {w: (n, s, d) for w, n, s, d in vfr["added"]}
    wc = {w: {"class": gfr.word_class.get(w, "not_mined"), "mined": added.get(w)} for w in AMBIG + FORCE_DEC + [w for w, _, _ in SUFFIX]}
    json.dump(wc, open(f"{W}/word_classes.json", "w"), indent=1)
    log("word classes (ambiguous / forced / suffix):", wc)
    M["word_classes"] = wc
    M["realism_France"] = realism(pfr, syn_fr, cutoff)
    score_pairs(s1t, s23t)
    del s1t, s23t, revt, pfr
    # ---- anti-shortcut: synthetic US and India from the same code (train S1 outside validation)
    s1r, s23r, revr = load_split("train")
    s1r = s1r.with_columns(is_val("entity_id").alias("val"))
    parts = [syn_fr]
    for T, seed in (("US", 404), ("India", 505)):
        v = json.load(open(find(f"syn-noise/vocab_{T}.json")))
        p = rank1_pairs(T, s1r, s23r, revr, 300_000, seed)
        mT = adapt(usin, T, p, cutoff)
        if T == "India":
            t2, r2 = mine_script(zip(p["s1_name"], p["s1_addr"], p["c_name"], p["c_addr"]))
            v["script"], v["script_p"] = t2, {"name": r2["p_name"] / 0.893, "addr": r2["p_addr"] / 0.993}
        parts.append(generate(T, s1r, mT, v, seed, N_S1[T])[0])
    syn = pl.concat(parts)
    assert syn.select("s1", "b").is_duplicated().sum() == 0
    syn.select("s1", "a", "b", "y", "op", "gen").write_parquet(f"{W}/synthetic_fr.parquet")
    log("wrote synthetic_fr.parquet", syn.height, syn.group_by("gen", "y").len().sort("gen", "y").to_dicts())
    out = [f"{r['gen']} y={r['y']} {r['op']:34s} | {r['a']}  ==>  {r['b']}" for r in syn.filter(pl.col("gen") == "France").head(300).iter_rows(named=True)]
    open(f"{W}/gen_samples.txt", "w").write("\n".join(out) + "\n")
    val_band_text(s1r, s23r)
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
