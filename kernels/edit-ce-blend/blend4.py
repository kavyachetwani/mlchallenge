"""edit-ce-blend (STEP 4, kernel 1): cross-encoder blend of the EDIT stage-2 model vs dec, on clean validation.

CE = jvmusic/ber-ce-base2 (e5-base continued from ber-ce-base on ber-ce-data2; ber-ce-base itself is 403 to me).
1. Clean validation S1: S1 with pairs in dec's val_scores (his blend.py convention) minus every S1 the CE trained on
   (ber-ce-data train.parquet = the small/base CE's list, which should hit exactly 1,335; ber-ce-data2 = base2's
   extra training S1).
2. Uncovered pairs: EDIT band pairs (.02 <= p < .998) with no CE2 score, on validation (all) and test (US / India
   only; France rows are copied from the best LB file later), scored with base2's saved model by his ce_train.py
   --model_dir. Counts logged before / after.
3. Validation: REF = dec p + CE2, NEW = EDIT p + CE2, logit blend sigmoid(w logit(p) + (1-w) logit(ce)) where a
   CE score exists (else p), his decode(thr, exclusivity). w in {.5, .6, .7} x thr in {.75, .8, .85}; paired per-S1
   bootstrap NEW - REF at the fixed point (0.6 / 0.75). GATE: delta >= +0.0002 at (0.6, 0.75).
   Primary clean set = the stacker chat's convention (exclude ber-ce-data's list only: 1,335 -> 94,379 S1 on
   dec's val set); also reported on a strict set that also excludes ber-ce-data2's S1 (base2 trained on them).
Outputs: step4a_metrics.json, step4a_report.md, ce2_new_val.parquet, ce2_new_test.parquet, progress.log.
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ber.io import find_dataset_dir, read_ground_truth, read_source, read_split
from ber.metric import macro_f05
from ber.pipeline import decode

W = "/kaggle/working"
T0 = time.time()
M = {"status": "running"}
W_REF, THR_REF = 0.6, 0.75     # fixed operating point (stacker chat: dec + base2 best at 0.6 / 0.75)


def log(*a):
    """Timestamped progress line (elapsed minutes) to stdout and progress.log."""
    line = f"{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m | " + " ".join(map(str, a))
    print(line, flush=True)
    with open(f"{W}/progress.log", "a") as f:
        f.write(line + "\n")


def save():
    """Rewrite step4a_metrics.json."""
    M["runtime_min"] = round((time.time() - T0) / 60, 1)
    json.dump(M, open(f"{W}/step4a_metrics.json", "w"), indent=1, default=str)


def find(pattern):
    """First /kaggle/input match of a recursive glob (fails loudly)."""
    h = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert h, f"missing input {pattern}"
    return h[0]


def blend(df, ce, w):
    """His blend.py blend: logit average with the CE where a CE score exists, else p."""
    lg = lambda c: (pl.col(c).clip(1e-6, 1 - 1e-6) / (1 - pl.col(c).clip(1e-6, 1 - 1e-6))).log()
    d = df.join(ce.select("s1", "m", "ce"), on=["s1", "m"], how="left")
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg("ce"))).exp())
    return d.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("p")).drop("ce")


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


def summ(f):
    """Overall / per-country / singletons / matched means of a per-S1 F frame."""
    out = {"f05": f["f"].mean(), "singletons": f.filter(pl.col("nt") == 0)["f"].mean(),
           "matched": f.filter(pl.col("nt") > 0)["f"].mean(), "n_s1": f.height}
    out.update({c: v for c, v in f.group_by("country").agg(pl.col("f").mean()).iter_rows()})
    return out


def paired(fa, fb, n_boot=2000, seed=0):
    """Mean per-S1 difference a - b with a 95% bootstrap interval over S1."""
    d = fa.join(fb.select("s1", pl.col("f").alias("fb")), on="s1")
    x = (d["f"] - d["fb"]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return {"delta": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": len(x), "better": int((x > 0).sum()), "worse": int((x < 0).sum())}


def texts(pairs, s1, s23):
    """Attach his CE text 'business_name | business_address' for both sides (columns a, b)."""
    t = lambda df: df.select("entity_id", (pl.col("business_name") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    return (pairs.join(t(s1).rename({"entity_id": "s1", "t": "a"}), on="s1")
                 .join(t(s23).rename({"entity_id": "m", "t": "b"}), on="m"))


def ce_score(df, model_dir, bs=256, maxlen=128):
    """His ce_train.py score() on CPU or GPU: same tokenizer / model / max_length / sigmoid(logit); fp16 autocast
    only on GPU (as his), fp32 on CPU. Returns the CE probabilities for columns a, b of df."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=1).to(dev).eval()
    x, y, out = df["a"].to_list(), df["b"].to_list(), []
    t = time.time()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            enc = tok(x[i:i + bs], y[i:i + bs], truncation=True, max_length=maxlen, padding=True, return_tensors="pt").to(dev)
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    lo = model(**enc).logits.squeeze(-1).float()
            else:
                lo = model(**enc).logits.squeeze(-1).float()
            out.append(torch.sigmoid(lo).cpu().numpy())
            if (i // bs) % 50 == 0:
                log(f"CE {dev} {i + len(out[-1])}/{len(x)} pairs, {(i + len(out[-1])) / (time.time() - t):.0f} pairs/s")
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def main():
    """Clean set, uncovered-pair CE scoring, validation blends and the gate."""
    dd = find_dataset_dir(os.path.dirname(find("dataset/train/train_ground_truth.tsv")).rsplit("/", 1)[0])
    dec_v = pl.read_parquet(find("ber-dec-train/**/val_scores.parquet"))
    new_v = pl.read_parquet(find("edit-dec-train/**/work/val_scores.parquet"))
    ce_v = pl.read_parquet(find("ber-ce-base2/**/ce_val.parquet"), columns=["s1", "m", "ce"])
    ce_t = pl.read_parquet(find("ber-ce-base2/**/ce_test.parquet"), columns=["s1", "m", "ce"])
    for nm, d in [("dec_val", dec_v), ("edit_val", new_v), ("ce2_val", ce_v), ("ce2_test", ce_t)]:
        assert d.select("s1", "m").is_duplicated().sum() == 0, nm
    log("dec val", dec_v.shape, "EDIT val", new_v.shape, "CE2 val", ce_v.shape, "CE2 test", ce_t.shape)
    trc = read_source(os.path.join(dd, "train", "train_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country")

    # 1. clean validation S1
    l1 = pl.read_parquet(find("datasets/**/ber-ce-data/**/train.parquet"), columns=["s1"]).unique()
    l2 = pl.read_parquet(find("datasets/**/ber-ce-data2/**/train.parquet"), columns=["s1"]).unique()
    his_ids = dec_v.select("s1").unique()
    n1 = his_ids.join(l1, on="s1", how="semi").height
    n12 = his_ids.join(pl.concat([l1, l2]).unique(), on="s1", how="semi").height
    ids_his1 = his_ids.join(l1, on="s1", how="anti").join(trc, on="s1")          # his clean set (small/base CE list)
    ids_his = his_ids.join(pl.concat([l1, l2]).unique(), on="s1", how="anti").join(trc, on="s1")
    union = pl.concat([dec_v.select("s1"), new_v.select("s1")]).unique()
    ids_u = union.join(l1, on="s1", how="anti").join(trc, on="s1")                         # primary
    ids_strict = union.join(pl.concat([l1, l2]).unique(), on="s1", how="anti").join(trc, on="s1")
    M["clean"] = {"dec_val_s1": his_ids.height, "ce_data_s1": l1.height, "ce_data2_s1": l2.height,
                  "excluded_by_ce_data": n1, "matches_1335": n1 == 1335, "excluded_by_ce_data_or_2": n12,
                  "clean_s1_his_set_ce_data_only": ids_his1.height, "clean_s1_his_set": ids_his.height, "clean_s1_union_set": ids_u.height,
                  "clean_s1_union_strict": ids_strict.height}
    log("clean set", M["clean"])
    truth = read_ground_truth(dd).filter(pl.col("s1").is_in(union["s1"].implode()))
    save()

    # 2. uncovered band pairs -> CE2 scoring with his ce_train.py --model_dir
    band = (pl.col("p") >= 0.02) & (pl.col("p") < 0.998)
    unc_v = new_v.filter(band).join(ce_v, on=["s1", "m"], how="anti")
    new_t = pl.read_parquet(find("edit-dec-test/**/work/test_scores.parquet"))
    tec = read_source(os.path.join(dd, "test", "test_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country")
    unc_t = (new_t.filter(band).join(tec, on="s1").filter(pl.col("country").is_in(["US", "India"]))
             .join(ce_t, on=["s1", "m"], how="anti").drop("country"))
    M["uncovered_before"] = {"val_band": new_v.filter(band).height, "val_uncovered": unc_v.height,
                             "test_band_us_in": new_t.filter(band).join(tec, on="s1").filter(pl.col("country").is_in(["US", "India"])).height,
                             "test_uncovered_us_in": unc_t.height}
    log("uncovered before", M["uncovered_before"])
    cd = f"{W}/ce_in"
    os.makedirs(cd, exist_ok=True)
    s1, s23 = read_split(dd, "train")
    texts(unc_v, s1, s23).select("s1", "m", "y", "p", "a", "b").write_parquet(f"{cd}/val_band.parquet")
    s1, s23 = read_split(dd, "test")
    texts(unc_t, s1, s23).select("s1", "m", "p", "a", "b").write_parquet(f"{cd}/test_band.parquet")
    del s1, s23
    model_dir = os.path.dirname(find("ber-ce-base2/**/config.json"))
    log("CE2 model dir", model_dir)
    t = time.time()
    rc = 0
    dv = pl.read_parquet(f"{cd}/val_band.parquet")
    add_v = dv.select("s1", "m", pl.Series("ce", ce_score(dv, model_dir)))
    add_v.write_parquet(f"{W}/ce2_new_val.parquet")      # validation first: the gate only needs these
    log("val uncovered scored", add_v.height, f"{time.time() - t:.0f}s")
    ce_v2 = pl.concat([ce_v, add_v]).unique(["s1", "m"], keep="last")
    M["uncovered_after"] = {"val_seconds": round(time.time() - t), "val_scored": add_v.height,
                            "val_still_uncovered": new_v.filter(band).join(ce_v2, on=["s1", "m"], how="anti").height}
    log("uncovered after (val)", M["uncovered_after"])
    save()

    # 3. validation blends (clean union set; REF also on his exact clean set for reproduction)
    def run(v, ce, w, thr, ids, tr):
        """Per-S1 F of his decode(thr, exclusivity) on the blended validation pairs of the given S1."""
        vb = blend(v.filter(pl.col("s1").is_in(ids["s1"].implode())), ce, w)
        return per_s1_f(decode(vb, thr, True), tr, ids)
    M["ref_repro"] = {"dec_alone_his_clean_thr.8": summ(run(dec_v, ce_v.head(0), 1.0, 0.8, ids_his1, truth)),
                      "dec_alone_his_clean_best_thr (his 0.98651)": max((summ(run(dec_v, ce_v.head(0), 1.0, t, ids_his1, truth))["f05"], t)
                                                          for t in [0.7, 0.75, 0.8, 0.85, 0.9]),
                      "REF_his_clean_0.6_0.75 (stacker 0.98942)": summ(run(dec_v, ce_v, W_REF, THR_REF, ids_his1, truth)),
                      "REF_his_clean_0.6_0.8": summ(run(dec_v, ce_v, 0.6, 0.8, ids_his1, truth))}
    log("reproduction", M["ref_repro"])
    grid = {}
    for w in (0.5, 0.6, 0.7):
        for thr in (0.75, 0.8, 0.85):
            fr = run(dec_v, ce_v, w, thr, ids_u, truth)
            fn = run(new_v, ce_v2, w, thr, ids_u, truth)
            fn0 = run(new_v, ce_v, w, thr, ids_u, truth)       # NEW without the newly scored pairs
            key = f"w{w}_thr{thr}"
            grid[key] = {"REF": summ(fr), "NEW": summ(fn), "NEW_no_new_ce": summ(fn0), "paired": paired(fn, fr)}
            if (w, thr) == (W_REF, THR_REF):
                grid[key]["paired_no_new_ce"] = paired(fn0, fr)
                for c in ("US", "India"):
                    grid[key][f"paired_{c}"] = paired(fn.filter(pl.col("country") == c), fr.filter(pl.col("country") == c))
                grid[key]["paired_singletons"] = paired(fn.filter(pl.col("nt") == 0), fr.filter(pl.col("nt") == 0))
                fs_n, fs_r = run(new_v, ce_v2, w, thr, ids_strict, truth), run(dec_v, ce_v, w, thr, ids_strict, truth)
                grid[key]["strict_set"] = {"REF": summ(fs_r), "NEW": summ(fs_n), "paired": paired(fs_n, fs_r)}
            log(key, "REF", round(grid[key]["REF"]["f05"], 5), "NEW", round(grid[key]["NEW"]["f05"], 5),
                "delta", grid[key]["paired"])
            save()
    M["grid"] = grid
    g = grid[f"w{W_REF}_thr{THR_REF}"]
    assert g is grid["w0.6_thr0.75"]
    best_ref = max(grid, key=lambda k: grid[k]["REF"]["f05"])
    best_new = max(grid, key=lambda k: grid[k]["NEW"]["f05"])
    M["gate"] = {"delta_at_ref": g["paired"]["delta"], "ci95": g["paired"]["ci95"], "pass": g["paired"]["delta"] >= 0.0002,
                 "best_ref": [best_ref, grid[best_ref]["REF"]["f05"]], "best_new": [best_new, grid[best_new]["NEW"]["f05"]],
                 "best_new_minus_ref_at_ref": grid[best_new]["NEW"]["f05"] - g["REF"]["f05"]}
    log("GATE", M["gate"])
    L = [f"# STEP 4a: CE2 blend, clean validation (GATE {'PASS' if M['gate']['pass'] else 'FAIL'})", "",
         f"clean set: {json.dumps(M['clean'])}", "", f"uncovered before: {json.dumps(M['uncovered_before'])}",
         f"uncovered after: {json.dumps(M['uncovered_after'])}", "", "## Reproduction (his clean set)", "```",
         json.dumps(M["ref_repro"], indent=1, default=str), "```", "",
         "| w, thr | REF | NEW | NEW (no new CE) | paired NEW-REF | 95% CI | better/worse |", "|---|---|---|---|---|---|---|"]
    for k, r in grid.items():
        L.append(f"| {k} | {r['REF']['f05']:.5f} | {r['NEW']['f05']:.5f} | {r['NEW_no_new_ce']['f05']:.5f} | "
                 f"{r['paired']['delta']:+.5f} | [{r['paired']['ci95'][0]:+.5f}, {r['paired']['ci95'][1]:+.5f}] | "
                 f"{r['paired']['better']}/{r['paired']['worse']} |")
    L += ["", f"At REF's w/thr: {json.dumps({k: v for k, v in g.items() if k.startswith('paired')})}",
          f"REF: {json.dumps(g['REF'])}", f"NEW: {json.dumps(g['NEW'])}", "", f"GATE: {json.dumps(M['gate'])}"]
    open(f"{W}/step4a_report.md", "w").write("\n".join(L) + "\n")
    M["status"] = "gate done, scoring test"
    save()
    # test uncovered pairs (US / India) AFTER the gate: slow on CPU, only needed for the test files
    t = time.time()
    dt = pl.read_parquet(f"{cd}/test_band.parquet")
    add_t = dt.select("s1", "m", pl.Series("ce", ce_score(dt, model_dir)))
    add_t.write_parquet(f"{W}/ce2_new_test.parquet")
    M["uncovered_after"].update({"test_seconds": round(time.time() - t), "test_scored": add_t.height,
                                 "test_still_uncovered_us_in": unc_t.join(add_t, on=["s1", "m"], how="anti").height})
    log("uncovered after (test)", M["uncovered_after"])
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
        save()
        log("FINISHED", M["status"])
