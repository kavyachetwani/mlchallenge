"""[edit patch] STEP 2 paired evaluation, run after run.py --edit_s2 in the same kernel.

Compares EDIT (stage 2 with the edit features) and CONTROL (same stage 1, rows, seeds; no edit features) on the
validation S1 of the dec split (B = hash(11) in [450, 900), val = hash(13) % 10 == 0, no drop):
macro F0.5 with his decoders (overall / US / India / singletons / matched), the margin<0.05 bucket, the OOV
variant (word-odds features zeroed), a paired bootstrap over S1 of the per-S1 F0.5 difference, and the same on
the "clean" set (validation S1 minus the S1 the cross-encoder trained on, rebuilt from ce_data.py's selection).
Writes step2_metrics.json and step2_report.md next to the work dir.
"""
import glob
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ber.io import find_dataset_dir, read_ground_truth
from ber.metric import macro_f05
from ber.pipeline import decode, decode_f05, log

WK, OUT = sys.argv[1], sys.argv[2]
R = {}


def per_s1_f(pred, truth, ids, beta=0.5):
    """Per-S1 F_beta exactly as ber.metric.macro_f05 (frame s1, country, nt, f)."""
    b2 = beta * beta
    p = pred.select("s1", "m").unique().with_columns(pl.lit(1).alias("_p"))
    t = truth.select("s1", "m").unique().with_columns(pl.lit(1).alias("_t"))
    j = p.join(t, on=["s1", "m"], how="full", coalesce=True)
    g = j.group_by("s1").agg(pl.col("_p").sum().alias("np"), pl.col("_t").sum().alias("nt"),
                             (pl.col("_p").is_not_null() & pl.col("_t").is_not_null()).sum().alias("tp"))
    d = ids.join(g, on="s1", how="left").fill_null(0)
    return d.with_columns(
        pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0).when(pl.col("tp") == 0).then(0.0)
        .otherwise((1 + b2) * pl.col("tp") / ((1 + b2) * pl.col("tp") + b2 * (pl.col("nt") - pl.col("tp"))
                                              + (pl.col("np") - pl.col("tp")))).alias("f")).select("s1", "country", "nt", "f")


def summarise(f, bucket):
    """Overall / per-country / singletons / matched / margin-bucket means of a per-S1 F frame."""
    out = {"f05": f["f"].mean(), "singletons": f.filter(pl.col("nt") == 0)["f"].mean(),
           "matched": f.filter(pl.col("nt") > 0)["f"].mean(),
           "margin05": f.join(bucket, on="s1", how="semi")["f"].mean(), "n_s1": f.height}
    for c, v in f.group_by("country").agg(pl.col("f").mean()).iter_rows():
        out[c] = v
    return out


def best_thr(pairs, truth, ids):
    """His threshold grid (exclusivity on / off); returns (f05, (thr, excl))."""
    best = (-1, None)
    for excl in (True, False):
        for thr in list(np.arange(0.2, 0.96, 0.05)) + [0.97, 0.98, 0.99]:
            f = macro_f05(decode(pairs, thr, excl), truth, ids)["f05"]
            if f > best[0]:
                best = (f, (round(float(thr), 2), excl))
    return best


def paired(fa, fb, n_boot=1000, seed=0):
    """Mean per-S1 difference a - b and a 95% bootstrap interval over S1."""
    d = fa.join(fb.select("s1", pl.col("f").alias("fb")), on="s1")
    x = (d["f"] - d["fb"]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return {"delta": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "s1_changed": int((x != 0).sum()), "s1_better": int((x > 0).sum()), "s1_worse": int((x < 0).sum())}


def evaluate_set(tag, ids, truth, va, vc, vo, bucket):
    """All metrics for one S1 population."""
    res = {}
    arms = {"EDIT": va, "CONTROL": vc,
            "EDIT_OOV": vo.select("s1", "m", "y", pl.col("p_edit_oov").alias("p")),
            "CONTROL_OOV": vo.select("s1", "m", "y", pl.col("p_ctrl_oov").alias("p"))}
    F = {}
    for a, pr in arms.items():
        pr = pr.filter(pl.col("s1").is_in(ids["s1"].implode()))
        F[a] = per_s1_f(decode_f05(pr, True), truth, ids)
        res[a] = summarise(F[a], bucket)
        res[a]["thr_best"] = best_thr(pr, truth, ids)
        log(tag, a, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res[a].items()})
    res["paired_EDIT_minus_CONTROL"] = paired(F["EDIT"], F["CONTROL"])
    res["paired_OOV_EDIT_minus_CONTROL"] = paired(F["EDIT_OOV"], F["CONTROL_OOV"])
    for c in sorted(ids["country"].unique().to_list()):
        res[f"paired_{c}"] = paired(F["EDIT"].filter(pl.col("country") == c), F["CONTROL"].filter(pl.col("country") == c))
    res["paired_singletons"] = paired(F["EDIT"].filter(pl.col("nt") == 0), F["CONTROL"].filter(pl.col("nt") == 0))
    res["paired_margin05"] = paired(F["EDIT"].join(bucket, on="s1", how="semi"), F["CONTROL"].join(bucket, on="s1", how="semi"))
    lost = res["CONTROL"]["f05"] - res["CONTROL_OOV"]["f05"]
    res["oov_recovered_frac"] = (res["EDIT_OOV"]["f05"] - res["CONTROL_OOV"]["f05"]) / lost if lost > 0 else None
    log(tag, "paired", res["paired_EDIT_minus_CONTROL"], "OOV recovered", res["oov_recovered_frac"])
    return res


def clean_exclusions(s1n_ids, val_ids):
    """Rebuild the cross-encoder's training S1 (ce_data.py: rng(0).choice of 160k S1 outside the BIG model's
    validation S1, in train_s1n row order) from my ber-big regeneration's val_scores, and count how many of this
    run's validation S1 it hits (dec's clean set excluded exactly 1,335)."""
    hits = glob.glob("/kaggle/input/**/ta-regen-train/**/val_scores.parquet", recursive=True)
    if not hits:
        return None, {"error": "ta-regen-train val_scores not mounted"}
    taken = pl.read_parquet(hits[0], columns=["s1"])["s1"].unique()
    free = np.where(~s1n_ids.is_in(taken.implode()).to_numpy())[0]
    pick = np.random.default_rng(0).choice(free, min(160_000, len(free)), replace=False)
    ce = pl.DataFrame({"s1": s1n_ids.gather(pick)})
    n = val_ids.join(ce, on="s1", how="semi").height
    return ce, {"big_val_s1": taken.len(), "free": len(free), "ce_s1": ce.height, "overlap_with_val": n,
                "matches_1335": n == 1335}


def main():
    """Load outputs, build the populations, evaluate, write json + md."""
    s1n = pl.read_parquet(f"{WK}/train_s1n.parquet", columns=["entity_id", "country"])
    h = s1n.select((pl.col("entity_id").hash(11) % 1000).alias("h"), ((pl.col("entity_id").hash(13) % 10) == 0).alias("v"))
    B = ((h["h"] >= 450) & (h["h"] < 900) & h["v"]).to_numpy()
    ids = s1n.filter(pl.Series(B)).select(pl.col("entity_id").alias("s1"), "country")
    dd = find_dataset_dir(os.path.dirname(glob.glob("/kaggle/input/**/dataset/train", recursive=True)[0]))
    truth = read_ground_truth(dd).filter(pl.col("s1").is_in(ids["s1"].implode()))
    va = pl.read_parquet(f"{WK}/val_scores.parquet")
    vc = pl.read_parquet(f"{WK}/val_scores_ctrl.parquet")
    vo = pl.read_parquet(f"{WK}/val_scores_oov.parquet")
    assert va.height == vc.height == vo.height and va.select("s1", "m").is_duplicated().sum() == 0
    assert (va["m"] == vc["m"]).all() and (va["s1"] == vc["s1"]).all()
    sh = sorted(glob.glob(f"{WK}/s2feat_train/part_*.parquet"))
    bucket = (pl.scan_parquet(sh).filter(pl.col("is_val")).group_by("s1")
              .agg(pl.col("p1_margin_c").abs().min().alias("mm")).filter(pl.col("mm") < 0.05).select("s1").collect())
    R["val"] = {"val_s1": ids.height, "val_s1_with_pairs": va["s1"].n_unique(), "val_pairs": va.height,
                "truth_edges": truth.height, "margin05_s1": bucket.height}
    log("validation", R["val"])
    R["all"] = evaluate_set("ALL", ids, truth, va, vc, vo, bucket)
    ce, R["clean_check"] = clean_exclusions(s1n["entity_id"], ids)
    log("clean-set reconstruction", R["clean_check"])
    if ce is not None and R["clean_check"]["matches_1335"]:
        idc = ids.join(ce, on="s1", how="anti")
        R["clean"] = evaluate_set("CLEAN", idc, truth.join(ce, on="s1", how="anti"), va, vc, vo, bucket)
    json.dump(R, open(f"{OUT}/step2_metrics.json", "w"), indent=1, default=str)
    pop = "clean" if "clean" in R else "all"
    r = R[pop]
    L = [f"# STEP 2 paired evaluation (population: {pop}; clean check {R['clean_check']})", "",
         "| arm | F0.5 (F05 decoder) | US | India | singletons | matched | margin<.05 | best thr |", "|---|---|---|---|---|---|---|---|"]
    for a in ["EDIT", "CONTROL", "EDIT_OOV", "CONTROL_OOV"]:
        x = r[a]
        L.append(f"| {a} | {x['f05']:.5f} | {x.get('US', float('nan')):.5f} | {x.get('India', float('nan')):.5f} | "
                 f"{x['singletons']:.5f} | {x['matched']:.5f} | {x['margin05']:.5f} | {x['thr_best'][0]:.5f} {x['thr_best'][1]} |")
    L += ["", "| paired delta (EDIT - CONTROL) | delta | 95% CI | S1 better / worse |", "|---|---|---|---|"]
    for k in [k for k in r if k.startswith("paired_")]:
        x = r[k]
        L.append(f"| {k[7:]} | {x['delta']:+.5f} | [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}] | {x['s1_better']} / {x['s1_worse']} |")
    L += ["", f"OOV recovered fraction: {r['oov_recovered_frac']}", "", "Validation:", json.dumps(R["val"])]
    open(f"{OUT}/step2_report.md", "w").write("\n".join(L) + "\n")
    log("step2 report written")


if __name__ == "__main__":
    main()
