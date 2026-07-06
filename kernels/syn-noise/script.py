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
import base64 as _b64, io as _io, sys as _sys, tarfile as _tar, subprocess as _sp
_sp.run("pip install -q rapidfuzz 2>&1 | tail -1", shell=True)
_BLOB = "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"
_tar.open(fileobj=_io.BytesIO(_b64.b64decode(_BLOB)), mode="r:gz").extractall("/kaggle/working")
_sys.path.insert(0, "/kaggle/working/syn")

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
