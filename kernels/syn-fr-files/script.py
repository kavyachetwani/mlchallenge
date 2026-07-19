"""syn-fr-files (STEP 4, CPU): safety check, sanity report and France probe files for the synthetic-trained CE.

1. US/India safety: his decode (exclusivity + threshold) + macro_f05 on CLEAN validation (dec val S1 minus every S1 in
   ber-ce-data / ber-ce-data2), dec p blended (logit, w 0.6) with base2's CE vs the new CE on the band; thr 0.75 / 0.8.
2. Sanity (France, no labels): mean new / old French CE on P_HN_A's suffix pairs and dropped changed-number pairs;
   band score distributions; France matches per S1 and empty rate after blending at w in {0.5, 0.6, 0.7}, thr 0.93;
   how the new CE scores pairs whose candidate adds exactly one word (ambiguous / suffix / decoy words).
3. Probe files on top of runs/sh-hn P_HN_A.tsv (NOT submitted): US/India rows byte-identical; France =
   decode(logit blend of dec-test3 p with the new CE at w, thr) with exclusivity, then the two P_HN_A rules:
   add P_HN_A's suffix pairs (if the record is unclaimed) and drop changed-number pairs whose blend < 0.998.
     SYN_FR_A: w = 0.6 (stand-in best), thr 0.93
     SYN_FR_B: same, thr rate-matched to P_HN_A's France matches per S1
   Official validator on each; diff_report.json vs P_HN_A.
Writes safety.json, sanity.json, diff_report.json, SYN_FR_A.tsv, SYN_FR_B.tsv, progress.log, metrics.json.
"""
import base64, glob, io, json, os, re, subprocess, sys, tarfile, time, traceback, unicodedata
from collections import Counter

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
EPS = 1e-6
W_STANDIN = 0.6
AMBIG = ["france", "club", "ecole", "comite", "amicale", "amis", "parents", "union", "primaire", "loisirs", "sportive",
         "fetes", "college", "lycee", "maison", "distribution"]
SUFFIX = ["fils", "cie", "services", "groupe", "developpement", "associes", "frs", "freres"]
DECOY = ["centre", "service", "federation", "compagnie"]


def log(*a):
    """Timestamped line with peak RSS."""
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(p):
    """Unique input path for a recursive glob."""
    h = sorted(set(glob.glob(f"/kaggle/input/**/{p}", recursive=True))); assert len(h) == 1, (p, h); return h[0]


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def blend(df, ce, w, out="q"):
    """Logit blend of p with a CE column where the CE is present; p elsewhere."""
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg(ce))).exp())
    return df.with_columns(pl.when(pl.col(ce).is_null()).then(pl.col("p")).otherwise(b).alias(out))


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def safety():
    """US/India clean-validation blend F0.5, base2 CE vs new CE (his decode + macro_f05)."""
    from ber.io import read_ground_truth, read_split
    from ber.metric import macro_f05
    from ber.pipeline import decode
    dd = find("dataset/train/train_ground_truth.tsv").rsplit("/", 2)[0]
    va = pl.read_parquet(find("ber-dec-train/work/val_scores.parquet"), columns=["s1", "m", "y", "p"])
    ce = pl.read_parquet(find("syn-cont-fr/ce_val_frsyn.parquet"), columns=["s1", "m", "ce_base2", "ce_new"])
    n0 = va.height
    va = va.join(ce, on=["s1", "m"], how="left"); assert va.height == n0
    seen = pl.concat([pl.read_parquet(find(f"datasets/jvmusic/{d}/train.parquet"), columns=["s1"]) for d in ("ber-ce-data", "ber-ce-data2")]).unique()
    ids = va.select("s1").unique().join(seen, on="s1", how="anti")
    trc = read_split(dd, "train")[0].select(pl.col("entity_id").alias("s1"), "country")
    ids = ids.join(trc, on="s1")
    va = va.join(ids.select("s1"), on="s1")
    truth = read_ground_truth(dd).join(ids.select("s1"), on="s1")
    log("safety: clean val S1", ids.height, "pairs", va.height, "band pairs with CE", va["ce_new"].is_not_null().sum())
    res = {}
    for name in ("ce_base2", "ce_new"):
        d = blend(va, name, 0.6)
        for thr in (0.7, 0.75, 0.8):
            r = macro_f05(decode(d.select("s1", "m", pl.col("q").alias("p")), thr, True), truth, ids.select("s1", "country"), by="country")
            res[f"{name}_thr{thr}"] = {"f05": round(r["f05"], 5), **{c: round(f, 5) for c, f in zip(r["by"]["country"], r["by"]["f"])}}
            log("safety", name, thr, res[f"{name}_thr{thr}"])
    json.dump(res, open(f"{W}/safety.json", "w"), indent=1)
    return res


def fold(s):
    """Lower-case, strip accents."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def toks(s):
    """Folded alphanumeric tokens."""
    return re.findall(r"[^\W_]+", fold(s))


def added_word_table(det, s1t, s23t):
    """New vs old CE on France pairs whose candidate name adds exactly one word and drops at most one."""
    n1 = dict(zip(s1t["entity_id"].to_list(), s1t["business_name"].fill_null("").to_list()))
    n2 = dict(zip(s23t["entity_id"].to_list(), s23t["business_name"].fill_null("").to_list()))
    rows = []
    for s1, m, new, old, p in det.select("s1", "m", "ce_prob", "ce_old", "p").iter_rows():
        a, b = set(toks(n1.get(s1, ""))), set(toks(n2.get(m, "")))
        add, drop = b - a, a - b
        if len(add) == 1 and len(drop) <= 1:
            rows.append((next(iter(add)), new, old, p))
    t = pl.DataFrame(rows, schema=["w", "new", "old", "p"], orient="row")
    agg = (t.group_by("w").agg(pl.len().alias("n"), pl.col("new").mean().round(4), pl.col("old").mean().round(4),
                               (pl.col("new") > 0.5).mean().round(4).alias("new_gt05"), (pl.col("old") > 0.5).mean().round(4).alias("old_gt05"),
                               pl.col("p").mean().round(4).alias("p_mean")))
    focus = agg.filter(pl.col("w").is_in(AMBIG + SUFFIX + DECOY)).sort("n", descending=True)
    log("single-added-word pairs", t.height, "| focus words:\n" + "\n".join(str(r) for r in focus.iter_rows(named=True)))
    return {"pairs": t.height, "focus": focus.to_dicts(), "top_by_n": agg.sort("n", descending=True).head(40).to_dicts()}


def france_decode(fr, qcol, thr, taken):
    """Exclusivity over France pairs (records already claimed by US/India rows excluded), then threshold."""
    d = fr.join(taken, on="m", how="anti")
    d = d.filter(pl.col(qcol) == pl.col(qcol).max().over("m"))
    return d.filter(pl.col(qcol) >= thr).select("s1", "m").unique()


def apply_rules(pred, det_q, suffix, s1_fr):
    """P_HN_A rules on a France prediction: drop changed-number pairs with blend < 0.998, add unclaimed suffix pairs."""
    drop = det_q.filter(pl.col("hn_changed") & (pl.col("q") < 0.998)).select("s1", "m")
    pred = pred.join(drop, on=["s1", "m"], how="anti")
    add = suffix.join(pred.select("m").unique(), on="m", how="anti")
    return pl.concat([pred, add]).unique(), drop.height, add.height


def write_file(path, raw_lines, fr_ids, pred):
    """Rewrite only France rows of P_HN_A; every other line is copied byte-for-byte."""
    agg = dict(pred.group_by("s1").agg(pl.col("m").sort().str.join(",")).iter_rows())
    with open(path, "w", encoding="utf-8", newline="") as f:
        for i, line in enumerate(raw_lines):
            if i == 0:
                f.write(line); continue
            s1 = line.split("\t", 1)[0]
            if s1 in fr_ids:
                f.write(f"{s1}\t{agg.get(s1, '')}\n")
            else:
                f.write(line)


def main():
    """Safety, sanity, probe files."""
    blob = BLOB
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz").extractall(W)
    subprocess.run("pip install -q sparse_dot_topn indic_transliteration rapidfuzz 2>&1 | tail -1", shell=True)
    sys.path.insert(0, f"{W}/code/src")
    M["safety"] = safety()
    # ---- France inputs
    tdir = find("dataset/test/test_source1.tsv").rsplit("/", 1)[0]
    rd = lambda p, c: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=c)
    s1t = rd(f"{tdir}/test_source1.tsv", ["entity_id", "business_name", "country"])
    s23t = pl.concat([rd(f"{tdir}/test_source{k}.tsv", ["entity_id", "business_name"]) for k in (2, 3)])
    fr_ids = set(s1t.filter(pl.col("country") == "France")["entity_id"].to_list()); nfr = len(fr_ids)
    s1_fr = pl.DataFrame({"s1": list(fr_ids)})
    det = pl.read_parquet(find("syn-cont-fr/ce_fr_syn_detail.parquet")).join(
        pl.read_parquet(find("syn-cont-fr/ce_fr_old.parquet")), on=["s1", "m"], how="left")
    sc = pl.read_parquet(find("ber-dec-test3/work/test_scores.parquet"), columns=["s1", "m", "p"]).join(s1_fr, on="s1")
    old_band = pl.read_parquet(find("ber-ce-fr-train/work/ce_test.parquet"), columns=["s1", "m", "ce"]).unique(["s1", "m"], keep="last")
    log("France S1", nfr, "dec-test3 France pairs", sc.height, "scored pairs", det.height, "old French CE band", old_band.height)
    san = {}
    for flag in ("suffix_added", "hn_dropped", "hn_changed", "in_band"):
        g = det.filter(pl.col(flag))
        san[flag] = {"n": g.height, "new_mean": round(float(g["ce_prob"].mean()), 4), "old_mean": round(float(g["ce_old"].mean()), 4),
                     "new_gt05": round(float((g["ce_prob"] > 0.5).mean()), 4), "old_gt05": round(float((g["ce_old"] > 0.5).mean()), 4)}
    b = det.filter(pl.col("in_band"))
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    san["band_quantiles"] = {"new": [round(float(x), 4) for x in np.quantile(b["ce_prob"].to_numpy(), qs)],
                             "old": [round(float(x), 4) for x in np.quantile(b["ce_old"].to_numpy(), qs)]}
    san["band_hist"] = {k: np.histogram(b[c].to_numpy(), bins=[0, .05, .2, .5, .8, .93, .98, 1.0001])[0].tolist() for k, c in (("new", "ce_prob"), ("old", "ce_old"))}
    log("sanity rule agreement / band", json.dumps(san))
    san["single_added_word"] = added_word_table(det, s1t, s23t)
    # ---- P_HN_A base
    pha_path = find("sh-hn/P_HN_A.tsv")
    raw = open(pha_path, encoding="utf-8", newline="").readlines()
    pha = read_lists(pha_path, "matched_entity_ids")
    base = read_lists(find("matching_results_dec_cebase_frv2_frce_fr93.tsv"), "matched_entity_ids")
    pha_fr = pha.filter(pl.col("s1").is_in(list(fr_ids)))
    taken = pha.filter(~pl.col("s1").is_in(list(fr_ids))).select("m").unique()
    suffix = det.filter(pl.col("suffix_added")).select("s1", "m")
    ref = {"matches_per_S1": round(pha_fr.height / nfr, 4), "empty": round(1 - pha_fr["s1"].n_unique() / nfr, 5)}
    log("P_HN_A France", ref)
    san["P_HN_A_France"] = ref
    # France pair table: all dec-test3 France pairs (+ suffix / changed pairs without p), new CE where scored
    fr = sc.join(det.select("s1", "m", "ce_prob"), on=["s1", "m"], how="full", coalesce=True)
    fr = fr.with_columns(pl.col("p").fill_null(0.5))      # pairs with no dec-test3 p (suffix pairs): p neutral, CE decides
    flags = det.select("s1", "m", "hn_changed")
    grid = {}
    for w in (0.5, 0.6, 0.7):
        f = blend(fr, "ce_prob", w)
        dq = f.join(flags, on=["s1", "m"], how="left").with_columns(pl.col("hn_changed").fill_null(False))
        pred = france_decode(f, "q", 0.93, taken)
        pr2, nd, na = apply_rules(pred, dq, suffix, s1_fr)
        grid[w] = {"blend_only": {"matches_per_S1": round(pred.height / nfr, 4), "empty": round(1 - pred["s1"].n_unique() / nfr, 5)},
                   "with_rules": {"matches_per_S1": round(pr2.height / nfr, 4), "empty": round(1 - pr2["s1"].n_unique() / nfr, 5),
                                  "dropped": nd, "added": na}}
        log("France w", w, "thr .93", grid[w])
    san["france_grid_thr093"] = grid
    json.dump(san, open(f"{W}/sanity.json", "w"), indent=1, default=str)
    M["sanity"] = {k: v for k, v in san.items() if k != "single_added_word"}
    # ---- probe files
    f = blend(fr, "ce_prob", W_STANDIN)
    dq = f.join(flags, on=["s1", "m"], how="left").with_columns(pl.col("hn_changed").fill_null(False))
    target = pha_fr.height
    best_thr, best_gap = 0.93, None
    for thr in [round(x, 4) for x in np.arange(0.80, 0.9995, 0.0025)]:
        p2, _, _ = apply_rules(france_decode(f, "q", thr, taken), dq, suffix, s1_fr)
        gap = abs(p2.height - target)
        if best_gap is None or gap < best_gap:
            best_thr, best_gap = thr, gap
    log("rate-matched thr", best_thr, "gap pairs", best_gap)
    val = find("validate_submission.py"); cfile = find("candidate_pairs_dec_frv2.tsv")
    rep = {}
    for name, thr in (("SYN_FR_A", 0.93), ("SYN_FR_B", best_thr)):
        p2, nd, na = apply_rules(france_decode(f, "q", thr, taken), dq, suffix, s1_fr)
        path = f"{W}/{name}.tsv"; write_file(path, raw, fr_ids, p2)
        rc = subprocess.run(f"python3 {val} --matching {path} --candidate {cfile} --test-dir {tdir}", shell=True, capture_output=True, text=True)
        new = read_lists(path, "matched_entity_ids")
        nonfr_same = all(a == b for a, b in zip(raw, open(path, encoding="utf-8", newline="").readlines()) if a.split("\t", 1)[0] not in fr_ids)
        kb = pha_fr.with_columns(pl.lit(1).alias("b")); kn = p2.with_columns(pl.lit(1).alias("n"))
        j = kb.join(kn, on=["s1", "m"], how="full", coalesce=True)
        addp, remp = j.filter(pl.col("b").is_null()), j.filter(pl.col("n").is_null())
        rep[name] = {"thr": thr, "w": W_STANDIN, "validator": "PASS" if rc.returncode == 0 else "FAIL", "validator_tail": rc.stdout[-300:] + rc.stderr[-300:],
                     "us_india_rows_byte_identical": nonfr_same, "France_S1_changed": pl.concat([addp["s1"], remp["s1"]]).n_unique(),
                     "France_S1_changed_pct": round(pl.concat([addp["s1"], remp["s1"]]).n_unique() / nfr * 100, 3),
                     "pairs_added": addp.height, "pairs_removed": remp.height, "rule_dropped": nd, "rule_added": na,
                     "France_matches_per_S1": round(p2.height / nfr, 4), "P_HN_A_matches_per_S1": ref["matches_per_S1"],
                     "France_empty": round(1 - p2["s1"].n_unique() / nfr, 5), "P_HN_A_empty": ref["empty"],
                     "total_rows": new["s1"].n_unique()}
        log(name, {k: v for k, v in rep[name].items() if k != "validator_tail"})
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1)
    M["files"] = rep
    M["status"] = "ok"


BLOB = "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"

if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        subprocess.run(f"rm -rf {W}/code", shell=True)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
