"""[edit patch] STEP 3 post-processing, run after run.py --stages test with the edit-dec-train model.

1. Key overlap of the new test_scores (s1, m, p) with dec's (jvmusic/ber-dec-test).
2. Pairs per S1 per band (p >= .998, .02-.998, .3-.9) per country, new vs dec.
3. Coverage of the new uncertain band (.02 <= p < .998) by dec's existing CE band scores. The CE files are not
   readable by me; ce_data.py scored exactly dec's band (.02 <= dec p < .998, all countries) and the French CE
   scored France's [.003, .9995). Coverage is computed from those definitions on dec's keys; the uncovered pairs
   are written to uncovered_band_pairs.parquet for a possible small CE re-scoring pass.
4. Standalone submission: exclusivity (each record keeps its best S1), then US / India 0.80 and France at the
   threshold whose France predicted pairs per S1 match the best LB file (matching_results_dec_cebase_frv2_frce.tsv),
   written with his write_id_lists and checked with the official validator. Not submitted.
Writes step3_metrics.json and step3_report.md.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ber.io import write_id_lists
from ber.pipeline import log

WK, OUT, TEST_DIR = sys.argv[1], sys.argv[2], sys.argv[3]
R = {}


def bands(ts, country):
    """Pairs per S1 per band per country for a (s1, m, p) frame (S1 = those with >= 1 scored pair)."""
    t = ts.join(country, on="s1")
    S = t.group_by("country").agg(pl.col("s1").n_unique().alias("S"))
    rows = []
    for nm, lo, hi in [("conf>=.998", 0.998, 2), ("band.02-.998", 0.02, 0.998), ("mid.3-.9", 0.3, 0.9)]:
        g = t.filter((pl.col("p") >= lo) & (pl.col("p") < hi)).group_by("country").agg(pl.len().alias("n"))
        rows += [{"band": nm, **r} for r in g.join(S, on="country").with_columns((pl.col("n") / pl.col("S")).alias("per_s1")).to_dicts()]
    return rows


def read_lists(path):
    """(s1, m) pairs of a matching_results.tsv."""
    d = pl.read_csv(path, separator="\t", quote_char=None, schema_overrides={"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8})
    return (d.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").fill_null("").str.split(",").alias("m"))
             .explode("m").filter(pl.col("m") != ""))


def main():
    """All STEP 3 checks and the standalone submission."""
    new = pl.read_parquet(f"{WK}/test_scores.parquet")
    dec = pl.read_parquet(glob.glob("/kaggle/input/**/ber-dec-test/**/test_scores.parquet", recursive=True)[0])
    t1 = pl.read_parquet(f"{WK}/test_s1n.parquet", columns=["entity_id", "country"])
    country = t1.rename({"entity_id": "s1"})
    assert new.select("s1", "m").is_duplicated().sum() == 0 and dec.select("s1", "m").is_duplicated().sum() == 0
    both = new.join(dec.rename({"p": "p_dec"}), on=["s1", "m"], how="inner")
    R["keys"] = {"new": new.height, "dec": dec.height, "common": both.height,
                 "common_share_of_new": both.height / new.height, "common_share_of_dec": both.height / dec.height,
                 "corr_p_common": float(np.corrcoef(both["p"].to_numpy(), both["p_dec"].to_numpy())[0, 1])}
    log("keys", R["keys"])
    both.write_parquet(f"{OUT}/new_vs_dec_common.parquet")

    R["bands_new"] = bands(new, country)
    R["bands_dec"] = bands(dec, country)

    # CE coverage of the new uncertain band
    nb = new.filter((pl.col("p") >= 0.02) & (pl.col("p") < 0.998)).join(country, on="s1")
    decb = dec.filter((pl.col("p") >= 0.02) & (pl.col("p") < 0.998)).select("s1", "m")
    fr_c = [c for c in nb["country"].unique().to_list() if c not in ("US", "India")]
    decfr = (dec.join(country, on="s1").filter(pl.col("country").is_in(fr_c) & (pl.col("p") >= 0.003) & (pl.col("p") < 0.9995))
             .select("s1", "m"))
    cov_base = nb.join(decb, on=["s1", "m"], how="semi")
    cov_any = nb.join(pl.concat([decb, decfr]).unique(), on=["s1", "m"], how="semi")
    unc = nb.join(pl.concat([decb, decfr]).unique(), on=["s1", "m"], how="anti").join(
        dec.select("s1", "m", pl.col("p").alias("p_dec")), on=["s1", "m"], how="left")
    unc.write_parquet(f"{OUT}/uncovered_band_pairs.parquet")
    R["ce_coverage"] = {
        "new_band_pairs": nb.height,
        "covered_by_dec_band_.02_.998": cov_base.height, "share_base": cov_base.height / max(nb.height, 1),
        "covered_incl_french_ce_band": cov_any.height, "share_incl_fr": cov_any.height / max(nb.height, 1),
        "uncovered": unc.height,
        "uncovered_by_country": unc.group_by("country").len().to_dicts(),
        "uncovered_reason": {"pair not in dec stage 2": unc.filter(pl.col("p_dec").is_null()).height,
                             "dec p < band": unc.filter(pl.col("p_dec") < 0.02).height,
                             "dec p >= band": unc.filter(pl.col("p_dec") >= 0.998).height}}
    log("CE coverage", R["ce_coverage"])

    # standalone submission
    ex = new.filter(pl.col("p") == pl.col("p").max().over("m")).join(country, on="s1")
    best = glob.glob("/kaggle/input/**/matching_results_dec_cebase_frv2_frce.tsv", recursive=True)
    thr = {"US": 0.80, "India": 0.80}
    if best:
        ref = read_lists(best[0]).join(country, on="s1")
        nfr = country.filter(pl.col("country").is_in(fr_c)).height
        target = ref.filter(pl.col("country").is_in(fr_c)).height
        exfr = ex.filter(pl.col("country").is_in(fr_c))["p"].to_numpy()
        grid = np.round(np.arange(0.50, 0.9995, 0.001), 3)
        counts = np.array([(exfr >= g).sum() for g in grid])
        k = int(np.argmin(np.abs(counts - target)))
        for c in fr_c:
            thr[c] = float(grid[k])
        R["france_rate_match"] = {"ref_file": os.path.basename(best[0]), "ref_france_pairs": target,
                                  "ref_pairs_per_s1": target / nfr, "thr": float(grid[k]), "new_france_pairs": int(counts[k]),
                                  "new_pairs_per_s1": counts[k] / nfr}
        log("France rate match", R["france_rate_match"])
    else:
        R["france_rate_match"] = {"error": "best LB file not mounted"}
        for c in fr_c:
            thr[c] = 0.97
    pred = ex.filter(pl.col("p") >= pl.col("country").replace_strict(thr, default=0.97, return_dtype=pl.Float64)).select("s1", "m")
    R["thresholds"] = thr
    R["pred_pairs"] = pred.height
    R["pred_per_country"] = pred.join(country, on="s1").group_by("country").agg(
        pl.len().alias("pairs"), pl.col("s1").n_unique().alias("s1_matched")).to_dicts()
    od = f"{OUT}/output"
    os.makedirs(od, exist_ok=True)
    s1_ids = t1["entity_id"].to_list()
    write_id_lists(f"{od}/candidate_pairs.tsv", s1_ids, new.select("s1", "m"), "candidate_entity_ids")
    write_id_lists(f"{od}/matching_results.tsv", s1_ids, pred, "matched_entity_ids")
    if best:     # row agreement with the best LB file, per country
        mine = read_lists(f"{od}/matching_results.tsv")
        def sets(d):
            return d.group_by("s1").agg(pl.col("m").sort().str.join(",").alias("ms"))
        cmp = (country.join(sets(mine), on="s1", how="left").join(sets(ref.drop("country")).rename({"ms": "ref"}), on="s1", how="left")
               .with_columns(pl.col("ms").fill_null(""), pl.col("ref").fill_null("")))
        R["row_agreement_vs_best_lb"] = cmp.group_by("country").agg((pl.col("ms") == pl.col("ref")).mean().alias("same")).to_dicts()
    v = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "validate_submission.py"), "--matching",
                        f"{od}/matching_results.tsv", "--candidate", f"{od}/candidate_pairs.tsv", "--test-dir", TEST_DIR],
                       capture_output=True, text=True)
    R["validator"] = (v.stdout + v.stderr)[-1500:]
    R["validator_pass"] = "PASS" in v.stdout
    log("validator", R["validator_pass"], R["validator"][-300:])
    json.dump(R, open(f"{OUT}/step3_metrics.json", "w"), indent=1, default=str)
    L = ["# STEP 3 (edit-dec-test)", "", f"keys: {json.dumps(R['keys'])}", "", "## bands per S1 (new vs dec)", "",
         "| band | country | new | dec |", "|---|---|---|---|"]
    dm = {(r["band"], r["country"]): r["per_s1"] for r in R["bands_dec"]}
    for r in sorted(R["bands_new"], key=lambda r: (r["band"], r["country"])):
        L.append(f"| {r['band']} | {r['country']} | {r['per_s1']:.3f} | {dm.get((r['band'], r['country']), float('nan')):.3f} |")
    L += ["", f"CE coverage: {json.dumps(R['ce_coverage'])}", "", f"France rate match: {json.dumps(R['france_rate_match'])}",
          f"thresholds: {thr}", f"predicted: {json.dumps(R['pred_per_country'])}",
          f"row agreement vs best LB file: {json.dumps(R.get('row_agreement_vs_best_lb'))}", "",
          f"validator PASS: {R['validator_pass']}", "```", R["validator"], "```"]
    open(f"{OUT}/step3_report.md", "w").write("\n".join(L) + "\n")
    log("step3 report written")


if __name__ == "__main__":
    main()
