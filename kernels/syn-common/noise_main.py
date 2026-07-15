"""syn-noise (STEP 1 + STEP 2 for the stand-in): learn the match-noise model and decoy-operation mix from labelled
train pairs, mine vocabularies label-free, and compare 1,000 synthetic US families with the real ones. CPU.

Labels: noise_model_US.json is learned from US labelled pairs ONLY (stand-in); noise_model_USIN.json from US + India
(France run). Validation-split S1 (hash(11)%1000 in [450,900) & hash(13)%10==0) are excluded from all learning.
India labels are never read for learning, mining or tuning here (asserted by construction: the only label reads are
filtered to US, or to US+India for the France model which the stand-in never uses).
Mining (vocab_US.json, vocab_India.json) reads no labels: pool record -> its reverse-dense rank-1 S1.
The mining cutoff is tuned on US labels only.
Outputs: noise_model_US.json, noise_model_USIN.json, vocab_US.json, vocab_India.json, family_stats.json,
sanity.md, synthetic_samples.txt, progress.log, metrics.json.
"""
import glob, json, os, random, resource, time, traceback
from collections import Counter

import numpy as np
import polars as pl
from rapidfuzz import fuzz

from generate import Generator
from learn import learn
from mine import mine_pairs, pools
from textops import case_class, fold, house_number, toks

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
N_MATCH, N_DECOY, N_MINE = 120_000, 60_000, 400_000


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(p):
    """Unique input path for a recursive glob."""
    h = sorted(set(glob.glob(f"/kaggle/input/**/{p}", recursive=True))); assert len(h) == 1, (p, h); return h[0]


def is_val(c):
    """His validation split (dec recipe)."""
    return (pl.col(c).hash(11) % 1000).is_between(450, 899) & ((pl.col(c).hash(13) % 10) == 0)


def load():
    """Raw S1 / S2-S3 text with row indices, GT edges, and reverse-dense rank-1 families tagged MATCH/OTHER/DECOY."""
    s1 = pl.read_parquet(find("ber-block-train/work/train_s1n.parquet"),
                         columns=["entity_id", "business_name", "business_address", "country"]).with_row_index("qi")
    s23 = pl.read_parquet(find("ber-block-train/work/train_s23n.parquet"),
                          columns=["entity_id", "business_name", "business_address", "src", "country"]).with_row_index("ci")
    s1 = s1.with_columns(is_val("entity_id").alias("val"))
    gt = (pl.read_csv(find("dataset/train/train_ground_truth.tsv"), separator="\t", quote_char=None, infer_schema=False)
          .select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
          .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    log("S1", s1.height, "S23", s23.height, "GT edges", gt.height, "val S1", int(s1["val"].sum()))
    rev = pl.scan_parquet(find("ber-dense2/work/train_dense_rev.parquet")).filter(pl.col("rdense_rank") == 1).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32)).collect()
    log("reverse-dense rank-1 pairs", rev.height)
    return s1, s23, gt, rev


def tag_families(s1, s23, gt, rev):
    """Label-bearing family table (for LEARNING only; never used by mining)."""
    matched = gt.select("m").unique().with_columns(pl.lit(True).alias("in_gt"))
    fam = (rev.join(s1.select("qi", pl.col("entity_id").alias("s1"), "country", "val",
                              pl.col("business_name").alias("s1_name"), pl.col("business_address").alias("s1_addr")), on="qi")
           .join(s23.select("ci", pl.col("entity_id").alias("m"), "src", pl.col("business_name").alias("c_name"),
                            pl.col("business_address").alias("c_addr")), on="ci")
           .join(gt.with_columns(pl.lit(True).alias("own")), on=["s1", "m"], how="left").join(matched, on="m", how="left")
           .with_columns(pl.when(pl.col("own")).then(pl.lit("MATCH")).when(pl.col("in_gt")).then(pl.lit("OTHER"))
                         .otherwise(pl.lit("DECOY")).alias("tag")).drop("own", "in_gt"))
    log("families", fam.height, fam.group_by("country", "tag").len().sort("country", "tag").to_dicts())
    return fam


def rows_of(df):
    """Polars rows -> learner dicts (src as '2'/'3')."""
    return [dict(s1_name=r["s1_name"] or "", s1_addr=r["s1_addr"] or "", c_name=r["c_name"] or "", c_addr=r["c_addr"] or "",
                 src=str(r["src"]).replace("S", "").replace("source", "")[-1:], tag=r["tag"]) for r in df.iter_rows(named=True)]


def learn_model(fam, countries, gt, s1, s23, seed):
    """Noise model from labelled pairs of the given countries (validation S1 excluded) + family-size distributions."""
    f = fam.filter(pl.col("country").is_in(countries) & ~pl.col("val"))
    mt = f.filter(pl.col("tag") == "MATCH"); dc = f.filter(pl.col("tag") == "DECOY")
    mt = mt.sample(min(N_MATCH, mt.height), seed=seed); dc = dc.sample(min(N_DECOY, dc.height), seed=seed)
    log("learning", countries, "MATCH", mt.height, "DECOY", dc.height, "src values", mt["src"].unique().to_list()[:5])
    t = time.time()
    model = learn(rows_of(pl.concat([mt, dc])))
    log("learned in", round(time.time() - t), "s; name keys", list(model["name"]), "addr keys", list(model["addr"]))
    # family-size distributions (all non-val S1 of these countries)
    ids = s1.filter(pl.col("country").is_in(countries) & ~pl.col("val")).select(pl.col("entity_id").alias("s1"))
    per = ids.join(gt.group_by("s1").len(), on="s1", how="left").with_columns(pl.col("len").fill_null(0))
    npos = per.group_by("len").len(name="c").sort("len")
    srcs = gt.join(ids, on="s1").join(s23.select(pl.col("entity_id").alias("m"), "src"), on="m")
    p_s2 = float((srcs["src"].cast(pl.Utf8).str.contains("2")).mean())
    dec = f.group_by("qi").agg((pl.col("tag") == "DECOY").sum().alias("d"))
    dec = ids.height - dec.height, dec.group_by("d").len(name="c").sort("d")
    ndec = {0: dec[0]}
    for r in dec[1].iter_rows():
        ndec[int(r[0])] = ndec.get(int(r[0]), 0) + r[1]
    tot = sum(ndec.values())
    model["family"] = {"n_pos": {int(a): round(b / per.height, 5) for a, b in npos.iter_rows()}, "p_s2": round(p_s2, 4),
                       "n_dec": {k: round(v / tot, 5) for k, v in sorted(ndec.items())}}
    log("family", countries, "p_s2", round(p_s2, 3), "n_pos", model["family"]["n_pos"], "n_dec", dict(list(model["family"]["n_dec"].items())[:8]))
    return model


def df_folded(names):
    """Document frequency of folded tokens over a name column (polars explode, then fold the vocabulary)."""
    t = (pl.DataFrame({"n": names}).with_row_index("i").with_columns(pl.col("n").fill_null("").str.to_lowercase()
         .str.extract_all(r"[^\W_]+").alias("t")).select("i", "t").explode("t").drop_nulls().unique())
    vc = t.group_by("t").len()
    df = Counter()
    for w, c in vc.iter_rows():
        df[fold(w)] += c
    return df


def tune_cutoff(fam):
    """Share of MATCH / DECOY / OTHER among US rank-1 pairs by name token-set similarity (US labels only)."""
    f = fam.filter((pl.col("country") == "US") & ~pl.col("val")).sample(100_000, seed=5)
    sims = [fuzz.token_set_ratio(" ".join(toks(a)), " ".join(toks(b))) for a, b in zip(f["s1_name"].fill_null(""), f["c_name"].fill_null(""))]
    f = f.with_columns(pl.Series("sim", sims))
    rows = []
    for c in [50, 60, 70, 80, 90]:
        g = f.filter(pl.col("sim") >= c)
        r = {"cutoff": c, "kept": g.height, "MATCH": round(float((g["tag"] == "MATCH").mean()), 4),
             "DECOY": round(float((g["tag"] == "DECOY").mean()), 4), "OTHER": round(float((g["tag"] == "OTHER").mean()), 4),
             "decoys_kept_share": round(g.filter(pl.col("tag") == "DECOY").height / max(f.filter(pl.col("tag") == "DECOY").height, 1), 4)}
        rows.append(r); log("cutoff", r)
    ok = [r for r in rows if r["OTHER"] <= 0.03]
    best = ok[0]["cutoff"] if ok else 80
    log("chosen cutoff", best)
    return best, rows


def mine_country(T, s1, s23, rev, cutoff, junk):
    """Label-free vocabulary of country T: pool records of T with their reverse-dense rank-1 S1."""
    p = (rev.join(s23.filter(pl.col("country") == T).select("ci", pl.col("business_name").alias("c_name"),
                                                            pl.col("business_address").alias("c_addr")), on="ci")
         .join(s1.select("qi", pl.col("business_name").alias("s1_name"), pl.col("business_address").alias("s1_addr")), on="qi"))
    log(T, "pool records with a rank-1 S1", p.height)
    p = p.sample(min(N_MINE, p.height), seed=11)
    names = pl.concat([s1.filter(pl.col("country") == T)["business_name"], s23.filter(pl.col("country") == T)["business_name"]])
    df = df_folded(names); log(T, "df vocabulary", len(df), "names", names.len())
    s1T = s1.filter(pl.col("country") == T)
    pl_ = pools(list(zip(s1T["business_name"].fill_null(""), s1T["business_address"].fill_null(""))))
    junk = set(junk)          # legal tokens are mined too: their house-number co-occurrence decides decoy vs noise
    t = time.time()
    v = mine_pairs(zip(p["s1_name"].fill_null(""), p["s1_addr"].fill_null(""), p["c_name"].fill_null(""), p["c_addr"].fill_null("")),
                   junk, cutoff, 5, df)
    v.update(pl_)
    log(T, "mined in", round(time.time() - t), "s: pairs kept", v["pairs_kept"], "added", len(v["added"]), "swaps", len(v["swaps"]),
        "abbrev", len(v["addr_abbrev"]), "streets", len(v["streets"]), "legal", v["legal_tokens"][:30])
    log(T, "TOP 50 ADDED [word, n, n_same_hn, n_diff_hn]:", v["added"][:50])
    log(T, "TOP 50 SWAPS:", v["swaps"][:50])
    log(T, "TOP 20 ADDR ABBREV:", v["addr_abbrev"][:20], "LEGAL RUNS:", v["legal_runs"][:15])
    return v


def feats(a_name, a_addr, b_name, b_addr):
    """Pairwise features used to compare synthetic with real pairs."""
    fa, fb = " ".join(toks(a_name)), " ".join(toks(b_name))
    ha, _ = house_number(a_addr); hb, _ = house_number(b_addr)
    return {"name_ratio": fuzz.ratio(fa, fb), "name_tset": fuzz.token_set_ratio(fa, fb),
            "addr_tset": fuzz.token_set_ratio(" ".join(toks(a_addr)), " ".join(toks(b_addr))),
            "hn_eq": float(ha is not None and ha == hb), "hn_missing": float(hb is None),
            "len_diff": len(toks(b_name)) - len(toks(a_name)), "b_len": len(b_name),
            "upper": float(case_class(b_name) == "upper"), "addr_empty": float(not (b_addr or "").strip())}


def sample_n(dist, rng):
    """Draw an int from a {k: p} dict."""
    ks = list(dist); return int(rng.choices(ks, [dist[k] for k in ks])[0])


def sanity(fam, model, vocab, s1, n=1000):
    """1,000 US S1: synthetic family (train density) vs their real MATCH / DECOY family members, feature by feature."""
    from scipy.stats import ks_2samp
    rng = random.Random(0)
    ids = fam.filter((pl.col("country") == "US") & ~pl.col("val")).select("qi").unique().sample(n, seed=3)
    real = fam.join(ids, on="qi").filter(pl.col("tag").is_in(["MATCH", "DECOY"]))
    g = Generator(model, vocab, seed=1)
    others = s1.filter(pl.col("country") == "US")["business_name"].sample(50000, seed=1).fill_null("").to_list()
    sub = s1.join(ids, on="qi")
    syn, ops = [], Counter()
    for r in sub.iter_rows(named=True):
        npos = max(1, min(4, sample_n(model["family"]["n_pos"], rng)))
        ndec = sample_n(model["family"]["n_dec"], rng)
        for nm, ad, y, op in g.family(r["business_name"] or "", r["business_address"] or "", npos, ndec, others, model["family"]["p_s2"]):
            syn.append({"y": y, **feats(r["business_name"] or "", r["business_address"] or "", nm, ad)}); ops[op] += 1
    rf = [{"y": int(t == "MATCH"), **feats(a or "", b or "", c or "", d or "")}
          for a, b, c, d, t in zip(real["s1_name"], real["s1_addr"], real["c_name"], real["c_addr"], real["tag"])]
    S, R = pl.DataFrame(syn), pl.DataFrame(rf)
    L = ["| class | feature | real mean | syn mean | real p10/p50/p90 | syn p10/p50/p90 | KS |", "|---|---|---|---|---|---|---|"]
    gaps = {}
    for y, cls in [(1, "positive"), (0, "decoy")]:
        s, r = S.filter(pl.col("y") == y), R.filter(pl.col("y") == y)
        for f in [c for c in S.columns if c != "y"]:
            ks = ks_2samp(s[f].to_numpy(), r[f].to_numpy()).statistic
            q = lambda x: "/".join(str(round(float(v), 2)) for v in np.percentile(x[f].to_numpy(), [10, 50, 90]))
            L.append(f"| {cls} | {f} | {r[f].mean():.3f} | {s[f].mean():.3f} | {q(r)} | {q(s)} | {ks:.3f} |")
            gaps[f"{cls}:{f}"] = round(float(ks), 4)
    L.insert(0, f"real pairs: {R.height} (pos {int(R['y'].sum())}), synthetic: {S.height} (pos {int(S['y'].sum())})\n")
    L.append("\nsynthetic operations: " + json.dumps(dict(ops.most_common())))
    open(f"{W}/sanity.md", "w").write("\n".join(L) + "\n")
    log("\n".join(L))
    M["sanity_ks"] = gaps; M["sanity_ops"] = dict(ops.most_common())


def samples(model, vocab, s1, T, k=40):
    """Human-readable synthetic families for a few S1 of T (TRAIN S1: logging only)."""
    g = Generator(model, vocab, seed=7); rng = random.Random(1)
    sub = s1.filter(pl.col("country") == T).sample(k, seed=9)
    others = s1.filter(pl.col("country") == T)["business_name"].sample(20000, seed=2).fill_null("").to_list()
    out = []
    for r in sub.iter_rows(named=True):
        out.append(f"\n=== {T} | {r['business_name']} | {r['business_address']}")
        for nm, ad, y, op in g.family(r["business_name"] or "", r["business_address"] or "", 2, 3, others, model["family"]["p_s2"]):
            out.append(f"  {'POS' if y else 'DEC'} {op:28s} | {nm} | {ad}")
    return out


def main():
    """STEP 1 + STEP 2 (stand-in) end to end."""
    s1, s23, gt, rev = load()
    fam = tag_families(s1, s23, gt, rev)
    m_us = learn_model(fam, ["US"], gt, s1, s23, 1)
    json.dump(m_us, open(f"{W}/noise_model_US.json", "w"), indent=1)
    m_usin = learn_model(fam, ["US", "India"], gt, s1, s23, 2)
    json.dump(m_usin, open(f"{W}/noise_model_USIN.json", "w"), indent=1)
    for key in ("S2", "S3"):
        n, a = m_us["name"][key], m_us["addr"][key]
        log(f"US {key} name: case {n['case']} rates {n['pair_rates']} typo {n['tok_typo_rate']} abbr {n['tok_abbrev_rate']} "
            f"drop {n['tok_drop_rate']} ops {n['char_ops']} n_added {n['n_added_words']}")
        log(f"US {key} name top confusion {n['confusion'][:25]} alias {n['alias_link'][:8]} num {n['num_templates'][:6]} web {n['web_templates'][:5]}")
        log(f"US {key} addr: case {a['case']} rates {a['pair_rates']} hn {a['hn']} typo {a['tok_typo_rate']} abbr {a['tok_abbrev_rate']}")
        log(f"US {key} addr junk {a['junk_components'][:10]} abbrev {a['abbrev_pairs'][:15]} hn_delta {dict(list(a['hn_delta'].items())[:10])}")
    log("US decoy mix", m_us["decoy"])
    cutoff, rows = tune_cutoff(fam); M["cutoff_table"] = rows; M["cutoff"] = cutoff
    junk = set()
    for key in ("S2", "S3"):
        n = m_us["name"][key]
        junk |= {w for w, _ in n["alias_junk"]} | {x for w, _ in n["alias_link"] for x in w.split()}
    del fam
    vocabs = {}
    for T in ["US", "India"]:
        vocabs[T] = mine_country(T, s1, s23, rev, cutoff, junk)
        json.dump(vocabs[T], open(f"{W}/vocab_{T}.json", "w"), indent=1)
    fam = tag_families(s1, s23, gt, rev)
    sanity(fam, m_us, vocabs["US"], s1)
    out = samples(m_us, vocabs["US"], s1, "US") + samples(m_us, vocabs["India"], s1, "India")
    open(f"{W}/synthetic_samples.txt", "w").write("\n".join(out) + "\n")
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
