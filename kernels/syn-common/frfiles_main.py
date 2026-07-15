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


BLOB = "BLOBDATA"

if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        subprocess.run(f"rm -rf {W}/code", shell=True)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
