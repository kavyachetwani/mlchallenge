"""Per-country macro F0.5 of stage-2 validation scores (optionally blended with a CE), using his decode + macro_f05.

  python scripts/syn_eval.py --data <ds> --val work/val_scores.parquet [--ce ce_valcands.parquet] --out eval.json

Validation S1 = his split exactly: hash(11)%1000 in [450, 900) and hash(13)%10 == 0 (all countries, singletons
included). Country is used for the per-country breakdown only.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import polars as pl
from ber.io import find_dataset_dir, read_ground_truth, read_split
from ber.metric import macro_f05
from ber.pipeline import decode, log

THRS = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95]
BAND = (0.02, 0.998)


def lg(c):
    """Clipped logit of a probability column (as his blend.py)."""
    x = pl.col(c).clip(1e-6, 1 - 1e-6)
    return (x / (1 - x)).log()


def val_ids(dd):
    """Validation S1 of the dec split with their country."""
    s1 = read_split(dd, "train")[0].select(pl.col("entity_id").alias("s1"), "country")
    h = pl.col("s1").hash(11) % 1000
    return s1.filter(h.is_between(450, 899) & ((pl.col("s1").hash(13) % 10) == 0))


def grid(pairs, ids, truth, col):
    """F0.5 per threshold, overall and per country (his decode with exclusivity)."""
    rows = []
    d = pairs.select("s1", "m", pl.col(col).alias("p"))
    for t in THRS:
        pred = decode(d, t, True)
        row = {"thr": t}
        for c in sorted(ids["country"].unique().to_list()):
            ic = ids.filter(pl.col("country") == c)
            r = macro_f05(pred.join(ic.select("s1"), on="s1"), truth.join(ic.select("s1"), on="s1"), ic.select("s1"))
            row[c] = round(r["f05"], 5)
            pc = pred.join(ic.select("s1"), on="s1").join(truth.with_columns(pl.lit(1).alias("hit")), on=["s1", "m"], how="left")
            row[f"{c}_FP"] = int(pc["hit"].null_count()); row[f"{c}_TP"] = int(pc["hit"].sum() or 0)
            row[f"{c}_FN"] = int(truth.join(ic.select("s1"), on="s1").height - row[f"{c}_TP"])
        rows.append(row)
    return rows


def main():
    """Evaluate the model alone and (if given) logit blends with the CE on the band; write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--ce", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--ws", default="0.5,0.6,0.7")
    a = ap.parse_args()
    dd = find_dataset_dir(a.data)
    ids = val_ids(dd)
    va = pl.read_parquet(a.val).select("s1", "m", "y", "p")
    assert va.height == va.select("s1", "m").unique().height, "duplicate (s1, m)"
    vs = va.select("s1").unique()
    log("val S1 (split)", ids.height, "val S1 with pairs", vs.height, "outside split", vs.join(ids, on="s1", how="anti").height)
    ids = ids.join(vs, on="s1", how="inner").vstack(ids.join(vs, on="s1", how="anti"))   # all split S1 (singletons kept)
    truth = read_ground_truth(dd).join(ids.select("s1"), on="s1")
    va = va.join(ids, on="s1", how="left")
    band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
    out = {"ids_by_country": ids.group_by("country").len().sort("country").to_dicts(),
           "band_by_country": va.filter(band).group_by("country").agg(pl.len().alias("band"),
                                                                     pl.col("y").mean().round(4).alias("pos")).sort("country").to_dicts()}
    log("band", out["band_by_country"])
    out["model"] = grid(va, ids, truth, "p")
    for r in out["model"]:
        log("model", r)
    if a.ce:
        ce = pl.read_parquet(a.ce, columns=["s1", "m", "ce"])
        n0 = va.height
        va = va.join(ce, on=["s1", "m"], how="left"); assert va.height == n0
        miss = va.filter(band & pl.col("ce").is_null()).height
        log("band pairs without CE score", miss); out["band_missing_ce"] = miss
        from sklearn.metrics import roc_auc_score
        vb = va.filter(band & pl.col("ce").is_not_null())
        out["auc"] = {c: {"model": round(roc_auc_score(g["y"], g["p"]), 4), "ce": round(roc_auc_score(g["y"], g["ce"]), 4)}
                      for (c,), g in vb.group_by("country")}
        log("band AUC", out["auc"])
        for w in [float(x) for x in a.ws.split(",")]:
            q = 1 / (1 + (-(w * lg("p") + (1 - w) * lg("ce"))).exp())
            vw = va.with_columns(pl.when(band & pl.col("ce").is_not_null()).then(q).otherwise(pl.col("p")).alias("q"))
            out[f"blend_w{w}"] = grid(vw, ids, truth, "q")
            for r in out[f"blend_w{w}"]:
                log("blend w", w, r)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
