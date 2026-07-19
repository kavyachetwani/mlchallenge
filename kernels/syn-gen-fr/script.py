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
import base64 as _b64, io as _io, sys as _sys, tarfile as _tar, subprocess as _sp
_sp.run("pip install -q rapidfuzz indic_transliteration 2>&1 | tail -1", shell=True)
_BLOB = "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"
_tar.open(fileobj=_io.BytesIO(_b64.b64decode(_BLOB)), mode="r:gz").extractall("/kaggle/working")
_sys.path.insert(0, "/kaggle/working/syn")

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
