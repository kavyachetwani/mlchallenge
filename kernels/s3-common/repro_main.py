"""s3-repro (STEP 1): reproduce 'dec alone' 0.98651 and the logit blends on CLEAN dec validation with his decoder.

Clean set A = val S1 minus ber-ce-data S1 (what EXPERIMENTS used: 1,335 excluded).
Clean set B = val S1 minus ber-ce-data U ber-ce-data2 S1 (needed whenever the base2 CE is used).
Also: which S1-id definition he used (val_scores S1 vs the full hash-defined validation slice), and a test-side
coverage check of every CE file against dec's test band (prep for STEP 3).
"""
from s3lib import *  # noqa: F401,F403  (inlined by build.py)

OUT = {"status": "started"}


def full_val_ids(tr_c):
    """His full validation slice: B slice (hash(11)%1000 in [450,900)) & is_val (hash(13)%10==0), no drop."""
    h = tr_c.select((pl.col("s1").hash(11) % 1000).alias("h"), (pl.col("s1").hash(13) % 10).alias("v"))
    return tr_c.filter(((h["h"] >= 450) & (h["h"] < 900) & (h["v"] == 0)).to_numpy())


def run_set(name, ces):
    """Load one clean set and score dec alone + each CE blend at his weights."""
    va, ids, truth = load_val("dec", ces)
    res = {"n_ids": ids.height, "n_pairs": va.height}
    b, rows = evaluate(va.with_columns(pl.col("p").alias("q")), ids, truth)
    res["dec_alone"] = b; log(f"[{name}] dec alone", b)
    for c in ces:
        for w in (0.7, 0.6, 0.5):
            b, rows = evaluate(blend_logit(va, c, w), ids, truth)
            res[f"{c}_w{w}"] = b; log(f"[{name}] {c} w={w}", b)
    return res, va, ids


def test_coverage():
    """dec test band vs each CE test file + French CE + dec-test3 (France v2 words) differences."""
    ts = pl.read_parquet(find(S2_SOURCES["dec"][1]), columns=["s1", "m", "p"])
    assert_unique(ts, "dec test")
    from ber.io import read_source
    tec = read_source(find("dataset/test/test_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country")
    ts = ts.join(tec, on="s1")
    band = ts.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1]))
    r = {"test_pairs": ts.height, "test_band": band.height}
    log("dec test pairs", ts.height, "band", band.height)
    srcs = {c: load_ce(c, "test") for c in CE_SOURCES}
    srcs["cefr"] = pl.read_parquet(find("notebooks/jvmusic/ber-ce-fr-train/**/ce_test.parquet"), columns=["s1", "m", "ce"]).rename({"ce": "cefr"})
    for c, d in srcs.items():
        j = band.join(d, on=["s1", "m"], how="left")
        cov = j.group_by("country").agg(pl.col(c).is_not_null().mean().round(4)).sort("country").to_dicts()
        extra = d.join(band, on=["s1", "m"], how="anti").height
        r[f"cov_{c}"] = cov; r[f"outside_band_{c}"] = extra
        log(f"test {c}: rows {d.height} band coverage {cov} rows outside dec band {extra}")
    t3 = pl.read_parquet(find("notebooks/jvmusic/ber-dec-test3/**/test_scores.parquet"), columns=["s1", "m", "p"]).rename({"p": "p3"})
    j = ts.join(t3, on=["s1", "m"], how="full", coalesce=True)
    j = j.join(tec.rename({"country": "c2"}), on="s1", how="left").with_columns(pl.coalesce("country", "c2").alias("country"))
    d3 = j.group_by("country").agg(pl.len().alias("pairs"), pl.col("p").is_null().sum().alias("only_test3"),
                                   pl.col("p3").is_null().sum().alias("only_dec"),
                                   ((pl.col("p") - pl.col("p3")).abs() > 0.01).sum().alias("changed_gt_0.01")).sort("country")
    r["dec_test3_vs_dec"] = d3.to_dicts(); log("dec-test3 vs dec-test:", d3)
    return r


def main():
    """STEP 1 end to end."""
    setup_his_code(BLOB)
    OUT["A_small_only"], va, ids = run_set("A", ("ces",))
    tr_c, _ = train_country()
    fv = full_val_ids(tr_c)
    vs = va.select("s1").unique()
    OUT["full_slice"] = {"full_val_s1": fv.height, "val_scores_s1_in_full": vs.join(fv, on="s1").height,
                         "val_scores_s1": vs.height}
    log("full hash validation slice", OUT["full_slice"])
    OUT["B_small_base2"], _, _ = run_set("B", ("ces", "ceb"))
    try:
        OUT["test"] = test_coverage()
    except Exception:
        OUT["test_error"] = traceback.format_exc(); log(OUT["test_error"])
    OUT["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["status"] = "error"; OUT["error"] = traceback.format_exc(); log(OUT["error"])
    finally:
        OUT["runtime_s"] = round(time.time() - T0)
        write_json(f"{W}/metrics.json", OUT)
        log("DONE", OUT["status"])
