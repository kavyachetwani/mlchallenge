"""edit-ce-sub (STEP 4, kernel 2, CPU): test files for NEW (EDIT p + CE2) and CONTROL (dec p + CE2).

US + India rows: blend (sigmoid(w logit(p) + (1-w) logit(ce)) where a CE2 score exists, else p), exclusivity,
threshold, at the FIXED operating point w 0.6 / thr 0.75 for both files (stacker chat: best for dec + base2 on the
clean set); the gate from edit-ce-blend's step4a_metrics.json must have passed.
France rows: copied byte-identical from matching_results_dec_cebase_frv2_frce.tsv (best LB, 0.983051).
Candidate file: US / India = the model's stage-2 pairs + its matches; France = candidate_pairs_dec_frv2.tsv rows
(the candidate file of the frv2 probes) + any France match missing from them, so every match is a candidate.
Official validator must PASS. diff_report.md: % rows changed per country vs the best file (France must be 0.0%).
Also blended_test_probs.parquet (s1, m, prob, p_stage2, ce) for every stage-2 test pair of the EDIT model.
Not submitted.
"""
import glob
import json
import os
import subprocess
import sys
import time

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ber.io import find_dataset_dir, read_source

W = "/kaggle/working"
T0 = time.time()
M = {"status": "running"}


def log(*a):
    """Timestamped progress line to stdout and progress.log."""
    line = f"{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m | " + " ".join(map(str, a))
    print(line, flush=True)
    with open(f"{W}/progress.log", "a") as f:
        f.write(line + "\n")


def find(pattern):
    """First /kaggle/input match of a recursive glob (fails loudly)."""
    h = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert h, f"missing input {pattern}"
    return h[0]


def blend(df, ce, w):
    """His blend.py blend (CE where available, else p); keeps the CE column for the stacker file."""
    lg = lambda c: (pl.col(c).clip(1e-6, 1 - 1e-6) / (1 - pl.col(c).clip(1e-6, 1 - 1e-6))).log()
    d = df.join(ce.select("s1", "m", "ce"), on=["s1", "m"], how="left")
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg("ce"))).exp())
    return d.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("prob"))


def read_lines(path):
    """Rows of a submission TSV as {s1: raw line} plus the header and the row order."""
    lines = open(path, encoding="utf-8").read().split("\n")
    header, rows = lines[0], [l for l in lines[1:] if l]
    return header, rows, {l.split("\t", 1)[0]: l for l in rows}


def build(tag, ts, ce, w, thr, country, best, cand_fr):
    """Write output_<tag>/matching_results.tsv + candidate_pairs.tsv; return per-country diff vs the best file."""
    usin = country.filter(pl.col("country").is_in(["US", "India"]))
    b = blend(ts.join(usin, on="s1", how="semi"), ce, w)
    ex = b.filter(pl.col("prob") == pl.col("prob").max().over("m"))
    pred = ex.filter(pl.col("prob") >= thr).select("s1", "m")
    mlist = pred.group_by("s1").agg(pl.col("m").unique(maintain_order=True).str.join(",").alias("l"))
    clist = (pl.concat([b.select("s1", "m"), pred]).unique(maintain_order=True)
             .group_by("s1").agg(pl.col("m").str.join(",").alias("l")))
    md, cd = dict(mlist.iter_rows()), dict(clist.iter_rows())
    ctry = dict(country.iter_rows())
    hdr_m, rows_m, best_m = best
    hdr_c, _, cand_fr_d = cand_fr
    od = f"{W}/output_{tag}"
    os.makedirs(od, exist_ok=True)
    added_fr = 0
    with open(f"{od}/matching_results.tsv", "w", encoding="utf-8") as fm, open(f"{od}/candidate_pairs.tsv", "w", encoding="utf-8") as fc:
        fm.write(hdr_m + "\n")
        fc.write("source1_entity_id\tcandidate_entity_ids\n")
        for line in rows_m:
            s1 = line.split("\t", 1)[0]
            if ctry.get(s1) in ("US", "India"):
                fm.write(f"{s1}\t{md.get(s1, '')}\n")
                fc.write(f"{s1}\t{cd.get(s1, '')}\n")
            else:                                       # France (and any unlabelled country): the best file's row
                fm.write(line + "\n")
                matched = [x for x in line.split("\t", 1)[1].split(",") if x] if "\t" in line else []
                cl = cand_fr_d.get(s1, f"{s1}\t").split("\t", 1)[1] if s1 in cand_fr_d else ""
                cs = [x for x in cl.split(",") if x]
                miss = [x for x in matched if x not in set(cs)]
                added_fr += len(miss)
                fc.write(f"{s1}\t{','.join(cs + miss)}\n")
    # diff vs the best file, per country
    _, rows_new, new_m = read_lines(f"{od}/matching_results.tsv")
    norm = lambda l: ",".join(sorted(x for x in (l.split("\t", 1)[1] if "\t" in l else "").split(",") if x))
    diff = {}
    for s1, line in best_m.items():
        c = ctry.get(s1, "?")
        d = diff.setdefault(c, [0, 0, 0])
        d[0] += 1
        d[1] += norm(line) != norm(new_m[s1])          # set changed
        d[2] += line != new_m[s1]                       # bytes changed
    res = {c: {"rows": v[0], "pct_set_changed": 100 * v[1] / v[0], "pct_bytes_changed": 100 * v[2] / v[0]} for c, v in diff.items()}
    val = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "scripts", "validate_submission.py"),
                          "--matching", f"{od}/matching_results.tsv", "--candidate", f"{od}/candidate_pairs.tsv",
                          "--test-dir", TEST_DIR], capture_output=True, text=True)
    out = {"w": w, "thr": thr, "pred_pairs_us_in": pred.height,
           "pred_per_country": pred.join(country, on="s1").group_by("country").agg(pl.len(), pl.col("s1").n_unique()).to_dicts(),
           "france_matches_added_to_candidates": added_fr, "diff_vs_best": res,
           "validator_pass": "PASS" in val.stdout, "validator": (val.stdout + val.stderr)[-800:]}
    log(tag, {k: v for k, v in out.items() if k != "validator"})
    return out, pred


def main():
    """Both files, the stacker probability file, the diff report."""
    global TEST_DIR
    dd = find_dataset_dir(os.path.dirname(find("dataset/train/train_ground_truth.tsv")).rsplit("/", 1)[0])
    TEST_DIR = os.path.join(dd, "test")
    country = read_source(os.path.join(TEST_DIR, "test_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country")
    g = json.load(open(find("edit-ce-blend/**/step4a_metrics.json")))
    assert g["gate"]["pass"], "STEP 4 gate did not pass; no test files"
    w, thr = 0.6, 0.75
    M["chosen"] = {"w": w, "thr": thr, "gate": g["gate"]}
    log("chosen", M["chosen"])
    ce = pl.concat([pl.read_parquet(find("ber-ce-base2/**/ce_test.parquet"), columns=["s1", "m", "ce"]),
                    pl.read_parquet(find("edit-ce-blend/**/ce2_new_test.parquet"), columns=["s1", "m", "ce"])]
                   ).unique(["s1", "m"], keep="last")
    new_t = pl.read_parquet(find("edit-dec-test/**/work/test_scores.parquet"))
    dec_t = pl.read_parquet(find("ber-dec-test/**/test_scores.parquet"))
    log("test pairs EDIT", new_t.height, "dec", dec_t.height, "CE2 scores", ce.height)
    best = read_lines(find("matching_results_dec_cebase_frv2_frce.tsv"))
    cand_fr = read_lines(find("candidate_pairs_dec_frv2.tsv"))
    assert len(best[1]) == country.height, "best file row count"
    M["NEW"], pn = build("new", new_t, ce, w, thr, country, best, cand_fr)
    M["CONTROL"], pc = build("control", dec_t, ce, w, thr, country, best, cand_fr)
    both = pn.join(pc, on=["s1", "m"], how="inner").height
    M["new_vs_control_us_in"] = {"new_pairs": pn.height, "control_pairs": pc.height, "common": both}
    bp = blend(new_t, ce, w).select("s1", "m", "prob", pl.col("p").alias("p_stage2"), "ce")
    bp.write_parquet(f"{W}/blended_test_probs.parquet")
    M["blended_probs"] = {"rows": bp.height, "with_ce": bp["ce"].is_not_null().sum(), "w": w}
    L = ["# STEP 4 diff report", "", f"chosen w/thr: {M['chosen']}", "",
         "| file | country | rows | % rows changed (set) | % rows changed (bytes) |", "|---|---|---|---|---|"]
    for tag in ("NEW", "CONTROL"):
        for c, r in sorted(M[tag]["diff_vs_best"].items()):
            L.append(f"| {tag} | {c} | {r['rows']} | {r['pct_set_changed']:.2f}% | {r['pct_bytes_changed']:.2f}% |")
    L += ["", f"NEW: {json.dumps({k: v for k, v in M['NEW'].items() if k not in ('diff_vs_best', 'validator')})}",
          f"CONTROL: {json.dumps({k: v for k, v in M['CONTROL'].items() if k not in ('diff_vs_best', 'validator')})}",
          f"NEW vs CONTROL (US/India matched pairs): {json.dumps(M['new_vs_control_us_in'])}",
          f"blended probs: {json.dumps(M['blended_probs'], default=str)}", "", "validator NEW:", "```", M["NEW"]["validator"], "```"]
    open(f"{W}/diff_report.md", "w").write("\n".join(L) + "\n")
    M["status"] = "done"


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        import traceback
        M["status"] = "error"
        M["error"] = repr(ex)
        log("ERROR", traceback.format_exc())
    finally:
        M["runtime_min"] = round((time.time() - T0) / 60, 1)
        json.dump(M, open(f"{W}/step4b_metrics.json", "w"), indent=1, default=str)
        log("FINISHED", M["status"])
