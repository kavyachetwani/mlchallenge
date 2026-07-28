"""final-merge (CPU): final_merge_v1 = avg_ce4_v2h + fam_v1 adds + R3 adds (+ R6 adds for v2), adds only.

1. Paired clean-val check of the combination (PROXY: dec p + ber-ce-base2 CE, w 0.6, exclusivity, thr 0.75 on the
   94,379 clean-val S1; reproduces 0.989421). Adds on top of the proxy prediction, mirroring the test builds:
     fam: family_prob_val_oof prob_oof >= 0.75, record not claimed by the proxy, best S1 per record;
     R3 : val_route_oof prob >= 0.70, claimed == 0, best S1 per record;
     R6 : (v2 only) same rule on its val oof table with its threshold.
   Exclusivity across sources: a record proposed by several sources goes to the highest-probability S1.
   Reported: base, each source alone, the combination; overall / US / India / singletons, on the fam folds
   (polars hash(7) % 2) and on the R3 folds (md5 % 2), plus added pairs and their precision.
2. Test: the ADDED pairs of each source file vs the base (matching_results_fam_v1.tsv, matching_results_r3_v1.tsv
   [, R6]) are merged onto the base with the same cross-source exclusivity (probabilities from family_prob_test /
   route_adds_test); records claimed by the base stay untouched; 0 removals. Candidate file = per-S1 union of the
   source candidate files (base order kept, new ids appended). France rows byte-identical (checked), validator
   --check-ids, diff_report.json.
Writes progress.log, metrics.json (always), val_combo.json, diff_report.json, final_merge_<v>/{matching_results,candidate_pairs}.tsv.
"""
import glob, hashlib, json, os, subprocess, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "mode": "PROXY"}
EPS, W_BLEND, THR_BASE = 1e-6, 0.6, 0.75
COUNTRIES = ["US", "India"]
VERSION = os.environ.get("MERGE_VERSION", "v2")
# source name -> (test matching file, test prob parquet, prob col, val oof parquet, val prob col, val claimed rule, thr)
SOURCES = {
    "fam": dict(owner="fam-gate", match="matching_results_fam_v1.tsv", cand="candidate_pairs_fam_v1.tsv",
                test_prob="family_prob_test.parquet", test_col="prob", val="family_prob_val_oof.parquet", val_col="prob_oof", thr=0.75),
    "R3": dict(owner="rt-build", match="matching_results_r3_v1.tsv", cand="candidate_pairs_r3_v1.tsv",
               test_prob=("rt-score", "route_adds_test.parquet"), test_col="prob", val=("rt-score", "val_route_oof.parquet"), val_col="prob", thr=0.70),
}
if VERSION == "v2":
    # R6 (chat 3, kernel rt-score2): no matching file; adds derived from its test probabilities with the gate's variant / t
    SOURCES["R6"] = dict(owner="rt-score2", match=None, cand=None, test_prob=("rt-score2", "route_adds_test_v2.parquet"),
                         test_col="prob", val=None, val_col="prob", thr=None)


def log(*a):
    """Timestamped progress line with peak RSS, to stdout and progress.log."""
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(name, owner):
    """Unique /kaggle/input path of file `name` inside the mounted input `owner`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if f"/{owner}/" in p)
    assert len(h) == 1, (name, owner, h)
    return h[0]


def src_path(spec, key, default_owner):
    """Path of a source's file given either 'file' or ('owner', 'file')."""
    v = spec[key]
    return find(v[1], v[0]) if isinstance(v, tuple) else find(v, default_owner)


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def merge_adds(tables):
    """Cross-source exclusivity: tables = {source: frame(s1, m, prob)}; each record goes to its highest-prob S1."""
    a = pl.concat([t.select("s1", "m", pl.col("prob").cast(pl.Float64)).with_columns(pl.lit(k).alias("source")) for k, t in tables.items()])
    a = a.sort("prob", descending=True)
    both = a.group_by("s1", "m").agg(pl.col("source").unique().sort().str.join("+").alias("sources"))
    return a.unique("m", keep="first").drop("source").join(both, on=["s1", "m"], how="left")


def per_s1_f(pred, truth, ids):
    """Per-S1 F0.5 frame (ids columns + f, nt)."""
    p = pred.select("s1", "m").unique().with_columns(pl.lit(1).alias("_p"))
    t = truth.with_columns(pl.lit(1).alias("_t"))
    j = p.join(t, on=["s1", "m"], how="full", coalesce=True)
    g = j.group_by("s1").agg(pl.col("_p").sum().alias("np"), pl.col("_t").sum().alias("nt"),
                             (pl.col("_p").is_not_null() & pl.col("_t").is_not_null()).sum().alias("tp"))
    d = ids.join(g, on="s1", how="left").with_columns(pl.col("np", "nt", "tp").fill_null(0))
    return d.with_columns(pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0).when(pl.col("tp") == 0).then(0.0)
                          .otherwise(1.25 * pl.col("tp") / (1.25 * pl.col("tp") + 0.25 * (pl.col("nt") - pl.col("tp")) + (pl.col("np") - pl.col("tp"))))
                          .alias("f"))


def summarize(f):
    """Mean F0.5 overall / per country / singletons / per fold (both fold definitions)."""
    r = {"all": f["f"].mean(), "singletons": f.filter(pl.col("nt") == 0)["f"].mean()}
    for c in COUNTRIES:
        r[c] = f.filter(pl.col("country") == c)["f"].mean()
    for fc in ("fold_fam", "fold_r3"):
        for k in (0, 1):
            r[f"{fc}{k}"] = f.filter(pl.col(fc) == k)["f"].mean()
            r[f"{fc}{k}_singletons"] = f.filter((pl.col(fc) == k) & (pl.col("nt") == 0))["f"].mean()
    return r


def resolve_r6():
    """Fill R6's threshold and val file from rt-score2's gate (chosen variant); stop if no variant passed."""
    if "R6" not in SOURCES:
        return
    m = json.load(open(find("metrics.json", "rt-score2")))
    best = m.get("chosen")
    M["R6_gate"] = {"chosen": best, **{v: {k: x for k, x in d.items() if k not in ("gate_table", "gate")} for v, d in m.get("variants", {}).items()}}
    log("R6 gate from rt-score2:", M["R6_gate"])
    assert best, "R6 gate FAILED in rt-score2: v2 not built"
    SOURCES["R6"]["thr"] = float(m["variants"][best]["t"])
    SOURCES["R6"]["val"] = ("rt-score2", f"val_route_oof_{best}.parquet")


def validation():
    """Step 1: paired clean-val check of each source and the combination."""
    dd = find("train_ground_truth.tsv", "train").rsplit("/", 2)[0]
    rd = lambda p, c: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=c)
    va = pl.read_parquet(find("val_scores.parquet", "ber-dec-train"), columns=["s1", "m", "p"])
    ce = pl.read_parquet(find("ce_val.parquet", "ber-ce-base2"), columns=["s1", "m", "ce"]).unique(["s1", "m"], keep="last")
    va = va.join(ce, on=["s1", "m"], how="left").with_columns(
        pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(1 / (1 + (-(W_BLEND * lg("p") + (1 - W_BLEND) * lg("ce"))).exp())).alias("q"))
    seen = pl.concat([pl.read_parquet(find("train.parquet", d), columns=["s1"]) for d in ("ber-ce-data", "ber-ce-data2")]).unique()
    trc = rd(f"{dd}/train/train_source1.tsv", ["entity_id", "country"]).rename({"entity_id": "s1"})
    ids = va.select("s1").unique().join(seen, on="s1", how="anti").join(trc, on="s1")
    ids = ids.with_columns((pl.col("s1").hash(7) % 2).cast(pl.Int8).alias("fold_fam"),
                           pl.col("s1").map_elements(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2, return_dtype=pl.Int8).alias("fold_r3"))
    va = va.join(ids.select("s1"), on="s1")
    gt = pl.read_csv(f"{dd}/train/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
    truth = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
             .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).join(ids.select("s1"), on="s1").unique())
    base = va.filter(pl.col("q") == pl.col("q").max().over("m")).filter(pl.col("q") >= THR_BASE).select("s1", "m")
    claimed = base.select("m").unique()
    log("clean val S1", ids.height, "pairs", va.height, "base pred", base.height)
    tset = truth.with_columns(pl.lit(1).alias("y"))
    adds = {}
    for k, s in SOURCES.items():
        v = pl.read_parquet(src_path(s, "val", s["owner"]))
        v = v.filter(pl.col(s["val_col"]) >= s["thr"]).join(ids.select("s1"), on="s1").join(claimed, on="m", how="anti")
        v = v.sort(s["val_col"], descending=True).unique("m", keep="first")
        adds[k] = v.select("s1", "m", pl.col(s["val_col"]).alias("prob"))
        log("val adds", k, adds[k].height)
    res = {"base": summarize(per_s1_f(base, truth, ids))}
    M["reproduction"] = round(res["base"]["all"], 6)
    log("REPRODUCTION base", res["base"]["all"], "(target 0.989421)")
    combos = {k: {k: adds[k]} for k in adds}
    combos["combined"] = adds
    info = {}
    for name, tabs in combos.items():
        a = merge_adds(tabs)
        res[name] = summarize(per_s1_f(pl.concat([base, a.select("s1", "m")]), truth, ids))
        prec = a.join(tset, on=["s1", "m"], how="left")["y"].fill_null(0).mean() if a.height else None
        info[name] = {"added": a.height, "precision": round(float(prec), 4) if prec is not None else None,
                      "by_country": a.join(ids.select("s1", "country"), on="s1").group_by("country").len().to_dicts(),
                      "overlap_records": int(a.filter(pl.col("sources").str.contains(r"\+")).height)}
    delta = {n: {k: round(res[n][k] - res["base"][k], 6) for k in res["base"]} for n in res if n != "base"}
    out = {"base": {k: round(v, 6) for k, v in res["base"].items()}, "delta": delta, "adds": info,
           "sum_of_parts_all": round(sum(delta[k]["all"] for k in adds), 6)}
    json.dump(out, open(f"{W}/val_combo.json", "w"), indent=1)
    M["val"] = out
    for n in delta:
        log("VAL", n, delta[n], info[n])
    return out


def test_build():
    """Step 2: merge the sources' test adds onto the base file; union of candidate files; validator."""
    tdir = find("test_source1.tsv", "test").rsplit("/", 1)[0]
    tec = pl.read_csv(f"{tdir}/test_source1.tsv", separator="\t", quote_char=None, infer_schema=False, columns=["entity_id", "country"]).rename({"entity_id": "s1"})
    usin = set(tec.filter(pl.col("country").is_in(COUNTRIES))["s1"].to_list())
    base_path, bcand_path = find("matching_results_avg_ce4_v2h.tsv", "ber-france-v2"), find("candidate_pairs_avg_ce4_v2.tsv", "ber-france-v2")
    raw = open(base_path, encoding="utf-8", newline="").readlines()
    base = read_lists(base_path, "matched_entity_ids")
    claimed = base.select("m").unique()
    tabs, cand_files = {}, [bcand_path]
    for k, s in SOURCES.items():
        if s["match"] is None:                        # adds derived from probabilities: prob >= thr, unclaimed, US/India, best S1
            pr = pl.read_parquet(src_path(s, "test_prob", s["owner"])).select("s1", "m", pl.col(s["test_col"]).alias("prob"))
            a = (pr.filter((pl.col("prob") >= s["thr"]) & pl.col("s1").is_in(list(usin))).join(claimed, on="m", how="anti")
                 .sort("prob", descending=True).unique("m", keep="first"))
            log(k, "derived adds", a.height, "thr", s["thr"], "from", pr.height, "scored pairs")
            tabs[k] = a
            continue
        f = read_lists(find(s["match"], s["owner"]), "matched_entity_ids")
        rem = base.join(f, on=["s1", "m"], how="anti").height
        a = f.join(base, on=["s1", "m"], how="anti")
        pr = pl.read_parquet(src_path(s, "test_prob", s["owner"])).select("s1", "m", pl.col(s["test_col"]).alias("prob")).unique(["s1", "m"])
        a = a.join(pr, on=["s1", "m"], how="left")
        log(k, "file adds", a.height, "removals vs base", rem, "adds without prob", a["prob"].is_null().sum(),
            "adds on claimed records", a.join(claimed, on="m").height, "non-US/India S1", a.filter(~pl.col("s1").is_in(list(usin))).height)
        assert rem == 0 and a.join(claimed, on="m").height == 0
        tabs[k] = a.with_columns(pl.col("prob").fill_null(1.0))
        cand_files.append(find(s["cand"], s["owner"]))
    add = merge_adds(tabs)
    lost = {k: t.join(add, on=["s1", "m"], how="anti").height for k, t in tabs.items()}
    log("merged adds", add.height, "lost to cross-source exclusivity", lost)
    adds = {}
    for s, m in add.select("s1", "m").iter_rows():
        adds.setdefault(s, []).append(m)
    # candidate union (base order kept, new ids appended)
    extra = {}
    for p in cand_files[1:]:
        for line in open(p, encoding="utf-8", newline="").readlines()[1:]:
            s, _, ms = line.rstrip("\n").partition("\t")
            extra.setdefault(s, []).extend(m for m in ms.split(",") if m)
    od = f"{W}/final_merge_{VERSION}"; os.makedirs(od, exist_ok=True)
    mpath, cpath = f"{od}/matching_results.tsv", f"{od}/candidate_pairs.tsv"
    with open(mpath, "w", encoding="utf-8", newline="") as f:
        for i, line in enumerate(raw):
            s = line.split("\t", 1)[0]
            if i == 0 or s not in adds:
                f.write(line); continue
            old = [m for m in line.rstrip("\n").split("\t")[1].split(",") if m]
            f.write(f"{s}\t{','.join(old + [m for m in adds[s] if m not in old])}\n")
    craw = open(bcand_path, encoding="utf-8", newline="").readlines()
    n_cand_added = 0
    with open(cpath, "w", encoding="utf-8", newline="") as f:
        for i, line in enumerate(craw):
            s = line.split("\t", 1)[0]
            if i == 0:
                f.write(line); continue
            old = [m for m in line.rstrip("\n").split("\t")[1].split(",") if m]
            seen = set(old); new = [m for m in extra.get(s, []) + adds.get(s, []) if not (m in seen or seen.add(m))]
            if not new:
                f.write(line); continue
            n_cand_added += len(new)
            f.write(f"{s}\t{','.join(old + new)}\n")
    newl = open(mpath, encoding="utf-8", newline="").readlines()
    assert len(newl) == len(raw)
    fr_ident = all(a == b for a, b in zip(raw, newl) if a.split("\t", 1)[0] not in usin)
    newc = open(cpath, encoding="utf-8", newline="").readlines()
    frc_ident = all(a == b for a, b in zip(craw, newc) if a.split("\t", 1)[0] not in usin)
    fin = read_lists(mpath, "matched_entity_ids")
    removed = base.join(fin, on=["s1", "m"], how="anti").height
    val = find("validate_submission.py", "ml-challenge")
    rc = subprocess.run(f"python3 {val} --matching {mpath} --candidate {cpath} --test-dir {tdir} --check-ids", shell=True, capture_output=True, text=True)
    log("validator rc", rc.returncode, rc.stdout[-700:], rc.stderr[-300:])
    ctry = tec.select("s1", "country")
    a2 = add.join(ctry, on="s1")
    rep = {"version": VERSION, "base": "matching_results_avg_ce4_v2h.tsv", "pairs_added": add.height, "pairs_removed": removed,
           "adds_by_source": {k: add.filter(pl.col("sources").str.contains(k)).height for k in tabs},
           "adds_by_source_country": a2.group_by("sources", "country").len().sort("sources", "country").to_dicts(),
           "lost_to_cross_source_exclusivity": lost, "S1_changed": add["s1"].n_unique(),
           "S1_changed_by_country": a2.group_by("country").agg(pl.col("s1").n_unique()).to_dicts(),
           "candidate_ids_added": n_cand_added, "France_rows_byte_identical_matching": fr_ident,
           "France_rows_byte_identical_candidates": frc_ident, "validator": "PASS" if rc.returncode == 0 and "PASS" in rc.stdout else "FAIL",
           "validator_tail": rc.stdout[-700:], "total_pairs_before": base.height, "total_pairs_after": fin.height}
    for c in COUNTRIES:
        n = tec.filter(pl.col("country") == c).height
        b = base.join(ctry, on="s1").filter(pl.col("country") == c).height
        rep[f"{c}_matches_per_S1"] = [round(b / n, 5), round((b + a2.filter(pl.col("country") == c).height) / n, 5)]
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1, default=str)
    M["test"] = {k: v for k, v in rep.items() if k != "validator_tail"}
    log("diff_report", M["test"])


def main():
    """Val check, then the file build."""
    M["version"] = VERSION
    resolve_r6()
    validation()
    test_build()
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
