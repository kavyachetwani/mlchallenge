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
