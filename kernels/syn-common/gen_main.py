"""syn-gen (STEP 3, CPU): synthetic labelled pairs for the stand-in + realism check.

  target T = India: families from India S1 OUTSIDE the validation split, India vocabulary (label-free, syn-noise),
                    US-learned noise model (noise_model_US.json). No India label is read anywhere in this kernel.
  anti-shortcut:    the same code on US S1 (outside validation) with the US vocabulary.
Density: positives per S1 = train distribution clipped to 1..4; decoys per S1 = 2 x a draw from the train decoy
distribution (test-like). Every rate is scaled per record by U(0.5, 1.5) inside the generator.
Realism check (no labels): adversarial AUC real vs synthetic India pairs on pairwise features, where "real" = India
pool records with their reverse-dense rank-1 S1 (name token-set >= the mining cutoff) and "synthetic" = generated
pairs, both without labels. Target < 0.75; the top features are logged.
Target-country adaptation (label-free, from T's own rank-1 pairs): generic noise RATES that differ by country
(address component drops / swaps / reorder, empty address, house-number formats, case, double spaces, web form) are
re-estimated on T's mined pairs, and an other-script operation (script.py) is mined; the decoy-operation mix and
typo model stay learned from US labels.
Outputs: synthetic.parquet (s1, a, b, y, op, gen), realism.json, gen_samples.txt, progress.log, metrics.json.
"""
import glob, json, random, resource, time, traceback
from collections import Counter

import numpy as np
import polars as pl
from rapidfuzz import fuzz

import copy

from generate import Generator
from learn import AddrStats, NameStats
from script import mine_script
from textops import case_class, fold, house_number, split_addr, toks

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
N_S1 = {"India": 60_000, "US": 20_000}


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
    """Integer draw from a {k: p} dict (keys may be strings after JSON)."""
    ks = list(dist); return int(rng.choices(ks, [dist[k] for k in ks])[0])


def rank1_pairs(T, s1, s23, rev, n, seed):
    """Unlabelled pool records of country T with their reverse-dense rank-1 S1 (text + source)."""
    p = (rev.join(s23.filter(pl.col("country") == T).select("ci", "src", pl.col("business_name").alias("c_name"),
                                                            pl.col("business_address").alias("c_addr")), on="ci")
         .join(s1.select("qi", pl.col("business_name").alias("s1_name"), pl.col("business_address").alias("s1_addr")), on="qi"))
    return p.sample(min(n, p.height), seed=seed).with_columns(pl.col(c).fill_null("") for c in ["c_name", "c_addr", "s1_name", "s1_addr"])


def adapt(model, T, pairs, cutoff):
    """Copy of the noise model with T's generic noise rates re-estimated on T's mined pairs (no labels)."""
    m = copy.deepcopy(model)
    ns, ad = {"S2": NameStats(), "S3": NameStats()}, {"S2": AddrStats(), "S3": AddrStats()}
    kept = 0
    for r in pairs.iter_rows(named=True):
        if fuzz.token_set_ratio(" ".join(toks(r["s1_name"])), " ".join(toks(r["c_name"]))) < cutoff:
            continue
        key = "S" + str(r["src"])[-1]
        ns[key].add(r["s1_name"], r["c_name"]); ad[key].add(r["s1_addr"], r["c_addr"]); kept += 1
    log(T, "adaptation pairs", kept)
    for src in ("S2", "S3"):
        a_t, n_t = ad[src].to_dict(), ns[src].to_dict()
        for key in (src, src + "_decoy"):
            a = m["addr"][key]; before = {"ncomp_delta": a["ncomp_delta"], "case": a["case"], "hn": a["hn"]}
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
            if key == src:
                log(T, src, "addr before", before, "after", {"ncomp_delta": a["ncomp_delta"], "case": a["case"], "hn": a["hn"],
                    "rates": {k: a["pair_rates"].get(k) for k in ("comp_swap", "comp_add", "comp_reorder", "empty")}})
                log(T, src, "name case", nm["case"], "rates", {k: nm["pair_rates"].get(k) for k in ("double_space", "web", "hyphen_join", "dup_token")})
    return m


def add_script(T, vocab, pairs, s1):
    """Mine T's other-script table (no labels) and store it with coverage-corrected record-level rates in vocab."""
    table, rates = mine_script(zip(pairs["s1_name"], pairs["s1_addr"], pairs["c_name"], pairs["c_addr"]))
    names = s1.filter(pl.col("country") == T).sample(50_000, seed=3)
    keys = set(table)
    cov_n = float(np.mean([bool(set(toks(x or "")) & keys) for x in names["business_name"]])) if keys else 0.0
    cov_a = float(np.mean([bool(set(toks(x or "")) & keys) for x in names["business_address"]])) if keys else 0.0
    p = {"name": min(1.0, rates["p_name"] / cov_n) if cov_n else 0.0, "addr": min(1.0, rates["p_addr"] / cov_a) if cov_a else 0.0}
    vocab["script"] = table; vocab["script_p"] = p
    top = sorted(table.items(), key=lambda kv: -sum(c for _, c in kv[1]))[:30]
    log(T, "script table", len(table), "rates", rates, "coverage name/addr", round(cov_n, 3), round(cov_a, 3), "p", p)
    log(T, "top script entries:", [(k, v[:2]) for k, v in top])
    M[f"script_{T}"] = {"entries": len(table), **rates, "p": p}
    return vocab


def generate(T, s1, model, vocab, seed):
    """Synthetic families for N_S1[T] non-validation S1 of country T."""
    rng = random.Random(seed)
    pool = s1.filter((pl.col("country") == T) & ~pl.col("val"))
    sub = pool.sample(N_S1[T], seed=seed)
    others = pool["business_name"].sample(50_000, seed=seed + 1).fill_null("").to_list()
    g = Generator(model, vocab, seed=seed)
    log(T, "generator: decoy words", len(g.dec_words), g.dec_words[:15], "| match-noise words", g.match_words[:15],
        "| legal runs", g.legal_runs[:10])
    rows, ops = [], Counter()
    fam = model["family"]
    for r in sub.iter_rows(named=True):
        n, a = r["business_name"] or "", r["business_address"] or ""
        npos = max(1, min(4, draw(fam["n_pos"], rng)))
        ndec = 2 * draw(fam["n_dec"], rng)
        for bn, ba, y, op in g.family(n, a, npos, ndec, others, fam["p_s2"]):
            rows.append((r["entity_id"], f"{n} | {a}", f"{bn} | {ba}", y, op, T, n, a, bn, ba)); ops[op] += 1
    df = pl.DataFrame(rows, schema=["s1", "a", "b", "y", "op", "gen", "an", "aa", "bn", "ba"], orient="row")
    n0 = df.height
    df = df.unique(["s1", "b"], keep="first")
    assert df.select("s1", "b").is_duplicated().sum() == 0
    log(T, "synthetic pairs", n0, "-> unique (s1, b)", df.height, "positive rate", round(df["y"].mean(), 3),
        "per S1", round(df.height / sub.height, 2))
    log(T, "operation counts", dict(ops.most_common()))
    M[f"ops_{T}"] = dict(ops.most_common()); M[f"pairs_{T}"] = df.height
    return df


def feats(an, aa, bn, ba):
    """Label-free pairwise features for the realism check."""
    fa, fb = " ".join(toks(an)), " ".join(toks(bn))
    ha, _ = house_number(aa); hb, _ = house_number(ba)
    ta, tb = set(toks(an)), set(toks(bn))
    return [fuzz.ratio(fa, fb), fuzz.token_set_ratio(fa, fb), fuzz.token_set_ratio(" ".join(toks(aa)), " ".join(toks(ba))),
            fuzz.ratio(fold(aa), fold(ba)), float(ha is not None and ha == hb), float(hb is None),
            (hb - ha) if (ha is not None and hb is not None) else 0, len(tb - ta), len(ta - tb), len(toks(bn)), len(bn),
            len(ba), len(split_addr(ba)) - len(split_addr(aa)), float(case_class(bn) == "upper"), float(case_class(bn) == "lower"),
            float(not ba.strip()), bn.count("  ") + ba.count("  "), float(any(ch.isdigit() for ch in bn)),
            float("." in bn and " " not in bn.strip()), sum(1 for c in bn + ba if ord(c) > 127)]


FEATS = ["name_ratio", "name_tset", "addr_tset", "addr_ratio", "hn_eq", "hn_missing", "hn_delta", "n_added", "n_dropped",
         "b_ntok", "b_name_len", "b_addr_len", "ncomp_delta", "upper", "lower", "addr_empty", "dbl_space", "name_digit",
         "web", "non_ascii"]


def realism(s1, s23, syn, cutoff):
    """Adversarial AUC: real India pool pairs (rev-dense rank 1, no labels) vs synthetic India pairs."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    rev = pl.scan_parquet(find("ber-dense2/work/train_dense_rev.parquet")).filter(pl.col("rdense_rank") == 1).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32)).collect()
    r = (rev.join(s23.filter(pl.col("country") == "India").select("ci", pl.col("business_name").alias("bn"),
                                                                   pl.col("business_address").alias("ba")), on="ci")
         .join(s1.filter(~pl.col("val")).select("qi", pl.col("business_name").alias("an"), pl.col("business_address").alias("aa")), on="qi")
         .sample(60_000, seed=4))
    real = [(an or "", aa or "", bn or "", ba or "") for an, aa, bn, ba in r.select("an", "aa", "bn", "ba").iter_rows()]
    real = [x for x in real if fuzz.token_set_ratio(" ".join(toks(x[0])), " ".join(toks(x[2]))) >= cutoff][:30_000]
    s = syn.filter(pl.col("gen") == "India").sample(min(30_000, syn.height), seed=5)
    fake = [(an, aa, bn, ba) for an, aa, bn, ba in s.select("an", "aa", "bn", "ba").iter_rows()]
    X = np.array([feats(*x) for x in real + fake], dtype=np.float32)
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31)
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    clf.fit(X, y)
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(clf, X[::5], y[::5], n_repeats=3, random_state=0, scoring="roc_auc")
    imp = sorted(zip(FEATS, pi.importances_mean.round(4).tolist()), key=lambda t: -t[1])
    means = {f: [round(float(X[y == 0, i].mean()), 3), round(float(X[y == 1, i].mean()), 3)] for i, f in enumerate(FEATS)}
    log("REALISM adversarial AUC (real vs synthetic India pairs)", round(auc, 4), "n", len(real), len(fake))
    log("top features (permutation AUC drop):", imp[:10])
    log("feature means real / synthetic:", means)
    return {"auc": round(float(auc), 4), "n_real": len(real), "n_syn": len(fake), "importance": imp, "means": means}


def main():
    """Generate India + US synthetic pairs, save, run the realism check."""
    s1 = pl.read_parquet(find("ber-block-train/work/train_s1n.parquet"),
                         columns=["entity_id", "business_name", "business_address", "country"]).with_row_index("qi")
    s1 = s1.with_columns(is_val("entity_id").alias("val"))
    s23 = pl.read_parquet(find("ber-block-train/work/train_s23n.parquet"),
                          columns=["business_name", "business_address", "country", "src"]).with_row_index("ci")
    rev = pl.scan_parquet(find("ber-dense2/work/train_dense_rev.parquet")).filter(pl.col("rdense_rank") == 1).select(
        pl.col("qi").cast(pl.UInt32), pl.col("ci").cast(pl.UInt32)).collect()
    log("S1", s1.height, "val", int(s1["val"].sum()), "S23", s23.height)
    model = json.load(open(find("syn-noise/noise_model_US.json")))
    noise_metrics = json.load(open(find("syn-noise/metrics.json")))
    cutoff = noise_metrics.get("cutoff", 50)
    parts = []
    for T, seed in [("India", 101), ("US", 202)]:
        vocab = json.load(open(find(f"syn-noise/vocab_{T}.json")))
        pairs = rank1_pairs(T, s1, s23, rev, 300_000, seed)
        mT = adapt(model, T, pairs.head(120_000), cutoff)
        vocab = add_script(T, vocab, pairs, s1)
        json.dump(mT, open(f"{W}/noise_model_adapted_{T}.json", "w"), indent=1)
        json.dump({k: vocab[k] for k in ("script", "script_p")}, open(f"{W}/script_{T}.json", "w"), ensure_ascii=False)
        parts.append(generate(T, s1, mT, vocab, seed))
    syn = pl.concat(parts)
    assert syn.select("s1", "b").is_duplicated().sum() == 0, "duplicate (s1, b)"
    syn.select("s1", "a", "b", "y", "op", "gen").write_parquet(f"{W}/synthetic.parquet")
    log("wrote synthetic.parquet", syn.height, syn.group_by("gen", "y").len().sort("gen", "y").to_dicts())
    out = []
    for T in ["India", "US"]:
        for r in syn.filter(pl.col("gen") == T).head(400).iter_rows(named=True):
            out.append(f"{T} y={r['y']} {r['op']:30s} | {r['a']}  ==>  {r['b']}")
    open(f"{W}/gen_samples.txt", "w").write("\n".join(out) + "\n")
    M["realism"] = realism(s1, s23, syn, cutoff)
    json.dump(M["realism"], open(f"{W}/realism.json", "w"), indent=1)
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
