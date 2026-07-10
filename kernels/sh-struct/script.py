"""sh-struct: structure hunt, steps 2-4 (CPU only, no model, no test labels).
Step 2 COLUMNS : raw header / tab counts / dtypes / nulls / 5 raw rows of every TSV, country and whitespace oddities.
Step 3 IDS/ORDER: entity_id format per source; on train true pairs, id and row-order relations, contiguity of an
                 S1's matches, whether unmatched records (decoys) sit next to a parent's matches; same statistics on
                 test using our submitted predictions (ber-probes) as a label-free stand-in.
Step 4 COUNTS  : generator match counts per S1 per country on train, pool sizes per S1 on test, implied France
                 matches per S1 vs what our best probe file predicts.
Writes structure.json, structure_log.txt, metrics.json to /kaggle/working."""
import glob, json, os, re, subprocess, sys, time

import numpy as np
import polars as pl

W = "/kaggle/working"
LOG = open(f"{W}/structure_log.txt", "w")
OUT = {}
PROBE = "matching_results_dec_cebase_frv2_frce_fr93.tsv"


def log(*a):
    """Print to stdout and the log file, flushed (organisers and teammates read the log)."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def find(name):
    """Return the first path under /kaggle/input whose basename is `name`."""
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def read_src(path):
    """Read a source TSV as strings with quoting off (fields may contain quotes), add the file row index."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0,
                     missing_utf8_is_empty_string=False)
    return df.with_row_index("row")


def spearman(a, b):
    """Spearman rank correlation of two numeric arrays (average ranks)."""
    ra = pl.Series(a).rank("average").to_numpy()
    rb = pl.Series(b).rank("average").to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ step 2
def raw_profile(path):
    """Header, tab-count histogram, BOM / CR / trailing-space counts and 5 raw lines of one TSV."""
    tabs, n, cr, trail, lead, first = {}, 0, 0, 0, 0, []
    with open(path, "rb") as f:
        head = f.readline()
        for line in f:
            n += 1
            t = line.count(b"\t"); tabs[t] = tabs.get(t, 0) + 1
            if line.endswith(b"\r\n"): cr += 1
            fields = line.rstrip(b"\r\n").split(b"\t")
            if any(x != x.rstrip() for x in fields): trail += 1
            if any(x != x.lstrip() for x in fields): lead += 1
            if len(first) < 5: first.append(line.decode("utf-8", "replace").rstrip("\n"))
    return {"header_raw": head.decode("utf-8", "replace").rstrip("\n"), "bom": head.startswith(b"\xef\xbb\xbf"),
            "rows": n, "tab_count_hist": {str(k): v for k, v in sorted(tabs.items())},
            "crlf_rows": cr, "rows_with_trailing_ws_field": trail, "rows_with_leading_ws_field": lead,
            "first5": first}


def step2(files):
    """Profile every TSV: raw layout, per-column null / empty rates, country values, whitespace quirks."""
    log("\n==== STEP 2: COLUMNS ====")
    res = {}
    for key, path in files.items():
        p = raw_profile(path)
        df = read_src(path)
        cols = {}
        for c in df.columns:
            if c == "row": continue
            s = df[c]
            cols[c] = {"dtype": str(s.dtype), "null": round(s.null_count() / len(s), 6),
                       "empty": round(float((s.fill_null("") == "").mean()), 6),
                       "n_unique": s.n_unique(),
                       "mean_len": round(float(s.fill_null("").str.len_chars().mean()), 2)}
        if "country" in df.columns:
            cols["country"]["values"] = {str(k): v for k, v in
                                         df["country"].value_counts().sort("count", descending=True).iter_rows()}
        p["columns"] = cols
        res[key] = p
        log(f"\n--- {key}  ({path})")
        log(json.dumps({k: v for k, v in p.items() if k != "first5"}, indent=1, ensure_ascii=False))
        for l in p["first5"]:
            log("   RAW:", repr(l))
    OUT["step2"] = res
    return res


# ------------------------------------------------------------------ step 3
def id_format(df, label):
    """Summarise entity_id shape: prefix, suffix length, char classes, numeric range, monotonicity vs row."""
    ids = df["entity_id"]
    suf = ids.str.replace(r"^S\d-", "")
    lens = suf.str.len_chars().value_counts().sort("count", descending=True).head(5).rows()
    alldig = bool(suf.str.contains(r"^\d+$").all())
    ishex = bool(suf.str.contains(r"^[0-9a-fA-F]+$").all())
    r = {"prefixes": ids.str.extract(r"^(S\d-)").value_counts().rows()[:5], "suffix_len_top": lens,
         "all_digits": alldig, "all_hex": ishex, "examples": ids.head(5).to_list() + ids.tail(3).to_list()}
    if alldig:
        num = suf.cast(pl.Int64)
        r.update({"num_min": int(num.min()), "num_max": int(num.max()), "n": len(num),
                  "spearman_num_vs_row": spearman(num.to_numpy(), df["row"].to_numpy()),
                  "sorted_by_id": bool((num.diff().drop_nulls() > 0).all()),
                  "dense_range": int(num.max()) - int(num.min()) + 1 == len(num)})
    # country runs: is the file grouped by country?
    if "country" in df.columns:
        c = df["country"].fill_null("")
        r["country_runs"] = int((c != c.shift(1)).sum())
    log(f"  {label}: {json.dumps(r, default=str)}")
    return r


def add_num(df):
    """Attach integer id suffix `num` (null if not all-digit) to a frame with entity_id."""
    return df.with_columns(pl.col("entity_id").str.replace(r"^S\d-", "").cast(pl.Int64, strict=False).alias("num"))


def pair_order_stats(pairs, s1, s23, label):
    """Row/ID relation statistics for (s1, m) pairs: Spearman, |delta| vs shuffled baseline, contiguity, neighbours."""
    a = s1.select(pl.col("entity_id").alias("s1"), pl.col("row").alias("r1"), pl.col("num").alias("n1"),
                  pl.col("country").alias("cty"))
    b = s23.select(pl.col("entity_id").alias("m"), pl.col("row").alias("r2"), pl.col("num").alias("n2"),
                   pl.col("src"), pl.col("N").alias("Nsrc"))
    p = pairs.join(a, on="s1").join(b, on="m")
    r = {"n_pairs": p.height}
    rng = np.random.default_rng(0)
    for src in (2, 3):
        q = p.filter(pl.col("src") == src)
        if q.height < 100: continue
        d = {"n": q.height,
             "spearman_row": spearman(q["r1"].to_numpy(), q["r2"].to_numpy())}
        if q["n1"].null_count() == 0 and q["n2"].null_count() == 0:
            d["spearman_id"] = spearman(q["n1"].to_numpy(), q["n2"].to_numpy())
            dn = (q["n2"] - q["n1"]).to_numpy()
            d["id_minus_s1id_quantiles"] = np.percentile(dn, [1, 10, 50, 90, 99]).tolist()
        # relative row position match: |r1/N1 - r2/N2| vs shuffled
        N1 = s1.height; N2 = int(q["Nsrc"][0])
        rel = np.abs(q["r1"].to_numpy() / N1 - q["r2"].to_numpy() / N2)
        sh = np.abs(rng.permutation(q["r1"].to_numpy()) / N1 - q["r2"].to_numpy() / N2)
        d["median_abs_relpos_diff"] = float(np.median(rel)); d["shuffled_median"] = float(np.median(sh))
        d["share_relpos_diff_lt_0.001"] = float((rel < 1e-3).mean()); d["shuffled_share_lt_0.001"] = float((sh < 1e-3).mean())
        # contiguity: S1s with >=2 matches in this source, row span of those matches
        g = q.group_by("s1").agg(pl.col("r2").min().alias("lo"), pl.col("r2").max().alias("hi"),
                                 pl.len().alias("k")).filter(pl.col("k") >= 2)
        if g.height:
            span = (g["hi"] - g["lo"]).to_numpy()
            # random baseline: expected span of k=2 uniform draws is N/3
            d["multi_S1"] = g.height; d["median_span_rows"] = float(np.median(span))
            d["share_span_le_10"] = float((span <= 10).mean()); d["random_expected_span_k2"] = N2 / 3
        r[f"S{src}"] = d
    # S2 vs S3 matches of the same S1: row relation between the two secondary files
    m2 = p.filter(pl.col("src") == 2).group_by("s1").agg(pl.col("r2").first().alias("x2"), pl.col("Nsrc").first().alias("N2"))
    m3 = p.filter(pl.col("src") == 3).group_by("s1").agg(pl.col("r2").first().alias("x3"), pl.col("Nsrc").first().alias("N3"))
    j = m2.join(m3, on="s1")
    if j.height > 100:
        r["S2_vs_S3_same_S1_spearman_row"] = spearman(j["x2"].to_numpy(), j["x3"].to_numpy())
    log(f"  {label}: {json.dumps(r, default=str)}")
    return r


def neighbour_stats(pairs, s23, s1, label, sample=20000):
    """For each matched S2/S3 record at row i of its file, what sits at row i+1: same S1's match, another S1's
    match, or an unmatched record; and is that unmatched neighbour name-similar to the parent S1 (vs random S1)?"""
    from rapidfuzz import fuzz
    owner = pairs.select("s1", "m").unique(subset="m")  # one owner per record (records can have >1 owner: rare)
    res = {}
    for src in (2, 3):
        f = s23.filter(pl.col("src") == src).select("entity_id", "row", "business_name").join(
            owner.rename({"m": "entity_id"}), on="entity_id", how="left").sort("row")
        nxt = f.with_columns(pl.col("s1").shift(-1).alias("s1_next"), pl.col("business_name").shift(-1).alias("name_next"),
                             pl.col("entity_id").shift(-1).alias("id_next"))
        mt = nxt.filter(pl.col("s1").is_not_null() & pl.col("id_next").is_not_null())
        base_matched = float(f["s1"].is_not_null().mean())
        d = {"records": f.height, "share_matched": base_matched,
             "next_same_S1": float((mt["s1_next"] == mt["s1"]).fill_null(False).mean()),
             "next_other_S1": float(((mt["s1_next"] != mt["s1"]) & mt["s1_next"].is_not_null()).mean()),
             "next_unmatched": float(mt["s1_next"].is_null().mean())}
        # name similarity of unmatched neighbour to the parent S1 vs to a random S1
        un = mt.filter(pl.col("s1_next").is_null())
        if un.height:
            un = un.sample(min(sample, un.height), seed=0).join(
                s1.select(pl.col("entity_id").alias("s1"), pl.col("business_name").alias("pname")), on="s1")
            rnd = s1["business_name"].sample(un.height, seed=1, with_replacement=True).to_list()
            nn = un["name_next"].fill_null("").to_list(); pn = un["pname"].fill_null("").to_list()
            sim_p = np.array([fuzz.token_set_ratio(x.lower(), y.lower()) for x, y in zip(nn, pn)])
            sim_r = np.array([fuzz.token_set_ratio(x.lower(), (y or "").lower()) for x, y in zip(nn, rnd)])
            d.update({"unmatched_next_name_sim_to_parent_mean": float(sim_p.mean()),
                      "unmatched_next_name_sim_to_random_S1_mean": float(sim_r.mean()),
                      "share_sim_parent_ge_80": float((sim_p >= 80).mean()),
                      "share_sim_random_ge_80": float((sim_r >= 80).mean())})
        res[f"S{src}"] = d
    log(f"  {label}: {json.dumps(res)}")
    return res


def step3(tr, te, gt_pairs, pred_pairs):
    """IDs and order on train (labels) and on test (our predictions as stand-in labels)."""
    log("\n==== STEP 3: IDS AND ORDER ====")
    r = {"format": {}}
    for split, (s1, s2, s3) in (("train", tr), ("test", te)):
        for k, df in (("S1", s1), ("S2", s2), ("S3", s3)):
            r["format"][f"{split}_{k}"] = id_format(df, f"{split} {k}")
    # train/test id-range overlap
    for k, i in (("S1", 0), ("S2", 1), ("S3", 2)):
        a, b = tr[i]["num"], te[i]["num"]
        if a.null_count() == 0 and b.null_count() == 0:
            r["format"][f"{k}_train_test_id_overlap"] = int(tr[i].join(te[i], on="entity_id").height)
            log(f"  {k} ids train [{a.min()},{a.max()}] test [{b.min()},{b.max()}] shared ids: {r['format'][f'{k}_train_test_id_overlap']}")

    def s23_of(t):
        """Concatenate S2/S3 with src tag and per-file size N."""
        return pl.concat([t[1].with_columns(pl.lit(2).alias("src"), pl.lit(t[1].height).alias("N")),
                          t[2].with_columns(pl.lit(3).alias("src"), pl.lit(t[2].height).alias("N"))], how="diagonal_relaxed")
    tr23, te23 = s23_of(tr), s23_of(te)
    r["train_true_pairs"] = pair_order_stats(gt_pairs, tr[0], tr23, "train TRUE pairs")
    r["train_neighbours"] = neighbour_stats(gt_pairs, tr23, tr[0], "train neighbours")
    r["test_pred_pairs"] = pair_order_stats(pred_pairs, te[0], te23, "test PREDICTED pairs (probe)")
    r["test_pred_neighbours"] = neighbour_stats(pred_pairs, te23, te[0], "test predicted neighbours")
    # per-country test (France separately)
    ctys = te[0]["country"].value_counts().sort("count", descending=True)["country"].to_list()
    r["test_pred_pairs_by_country"] = {}
    for c in ctys:
        ids = te[0].filter(pl.col("country") == c).select(pl.col("entity_id").alias("s1"))
        r["test_pred_pairs_by_country"][c] = pair_order_stats(pred_pairs.join(ids, on="s1"), te[0], te23, f"test pred {c}")
    # exact name+address overlap train<->test (same business reused across splits?)
    key = lambda d: d.select((pl.col("business_name").fill_null("").str.to_lowercase() + "|" +
                              pl.col("business_address").fill_null("").str.to_lowercase()).alias("k"))
    r["exact_name_addr_overlap"] = {}
    for k, i in (("S1", 0), ("S2", 1), ("S3", 2)):
        a = key(tr[i]).unique(); b = key(te[i]).unique()
        r["exact_name_addr_overlap"][k] = int(a.join(b, on="k").height)
    ta = key(te[0]).unique()
    r["exact_name_addr_overlap"]["testS1_vs_trainS2S3"] = int(pl.concat([key(tr[1]), key(tr[2])]).unique().join(ta, on="k").height)
    log(f"  exact (name|address) overlaps train vs test: {r['exact_name_addr_overlap']}")
    OUT["step3"] = r
    return r


# ------------------------------------------------------------------ step 4
def step4(tr, te, gt_raw, gt_pairs, pred_pairs):
    """Generator counts on train, pool sizes on test, implied France matches vs our probe predictions."""
    log("\n==== STEP 4: GENERATOR COUNTS ====")
    s1, s2, s3 = tr
    r = {}
    src_of = pl.col("m").str.slice(0, 2)
    per = gt_pairs.with_columns(src_of.alias("src")).group_by("s1").agg(
        (pl.col("src") == "S2").sum().alias("k2"), (pl.col("src") == "S3").sum().alias("k3"))
    base = s1.select(pl.col("entity_id").alias("s1"), "country").join(per, on="s1", how="left").fill_null(0)
    # ground truth covers every S1?
    r["gt_rows"] = gt_raw.height; r["train_S1"] = s1.height
    r["gt_S1_missing_from_gt"] = int(s1.height - s1.join(gt_raw.rename({"source1_entity_id": "entity_id"}), on="entity_id").height)
    # records matched by >1 S1
    mc = gt_pairs.group_by("m").len()
    r["records_with_multiple_S1"] = int((mc["len"] > 1).sum())
    joint = {}
    for c in base["country"].unique().sort().to_list():
        b = base.filter(pl.col("country") == c)
        jt = b.group_by("k2", "k3").len().with_columns((pl.col("len") / b.height).round(5).alias("p")).sort("len", descending=True)
        joint[c] = {"n_S1": b.height, "P_no_match": float(((b["k2"] + b["k3"]) == 0).mean()),
                    "mean_k2": float(b["k2"].mean()), "mean_k3": float(b["k3"].mean()),
                    "mean_k": float((b["k2"] + b["k3"]).mean()),
                    "P_k2_ge1": float((b["k2"] >= 1).mean()), "P_k3_ge1": float((b["k3"] >= 1).mean()),
                    "k_hist": {str(k): v for k, v in (b["k2"] + b["k3"]).value_counts().sort("k2").rows()[:12]},
                    "joint_top": [[int(a), int(bb), int(n), float(p)] for a, bb, n, p in jt.head(15).rows()]}
    r["train_joint"] = joint
    log("  train joint:", json.dumps(joint, indent=1))
    # pool sizes and decoys per S1 per country
    matched_ids = gt_pairs.select(pl.col("m").alias("entity_id")).unique().with_columns(pl.lit(1).alias("is_m"))

    def pools(t, with_labels):
        """Per country: S1 count, S2/S3 counts per S1, and (train) matched vs unmatched per S1 and matched share."""
        a, b2, b3 = t
        out = {}
        cs = sorted(set(a["country"].drop_nulls().unique().to_list()) | set(b2["country"].drop_nulls().unique().to_list())
                    | set(b3["country"].drop_nulls().unique().to_list()))
        for c in cs:
            n1 = a.filter(pl.col("country") == c).height
            d = {"n_S1": n1}
            for nm, b in (("S2", b2), ("S3", b3)):
                bc = b.filter(pl.col("country") == c)
                d[f"n_{nm}"] = bc.height; d[f"{nm}_per_S1"] = bc.height / max(n1, 1)
                if with_labels:
                    mm = bc.join(matched_ids, on="entity_id", how="left")["is_m"].fill_null(0)
                    d[f"{nm}_matched_per_S1"] = float(mm.sum()) / max(n1, 1)
                    d[f"{nm}_decoys_per_S1"] = float((1 - mm).sum()) / max(n1, 1)
                    d[f"{nm}_matched_share"] = float(mm.mean()) if bc.height else None
            out[c] = d
        return out

    r["train_pools"] = pools(tr, True); r["test_pools"] = pools(te, False)
    log("  train pools:", json.dumps(r["train_pools"], indent=1))
    log("  test pools:", json.dumps(r["test_pools"], indent=1))
    # cross-country matches in train?
    cc = gt_pairs.join(s1.select(pl.col("entity_id").alias("s1"), pl.col("country").alias("c1")), on="s1").join(
        pl.concat([s2, s3], how="diagonal_relaxed").select(pl.col("entity_id").alias("m"), pl.col("country").alias("c2")), on="m")
    r["train_cross_country_pairs"] = int((cc["c1"] != cc["c2"]).sum())
    # our predictions per S1 on test, per country
    t1 = te[0]
    pp = pred_pairs.with_columns(src_of.alias("src")).group_by("s1").agg(
        (pl.col("src") == "S2").sum().alias("k2"), (pl.col("src") == "S3").sum().alias("k3"))
    tb = t1.select(pl.col("entity_id").alias("s1"), "country").join(pp, on="s1", how="left").fill_null(0)
    pred = {}
    for c in tb["country"].unique().sort().to_list():
        b = tb.filter(pl.col("country") == c)
        pred[c] = {"n_S1": b.height, "pred_P_empty": float(((b["k2"] + b["k3"]) == 0).mean()),
                   "pred_mean_k2": float(b["k2"].mean()), "pred_mean_k3": float(b["k3"].mean()),
                   "pred_mean_k": float((b["k2"] + b["k3"]).mean())}
    r["test_pred"] = pred
    # implied true matches per test S1 under a country-invariant generator
    tp = r["train_pools"]; trc = [c for c in tp if tp[c]["n_S1"] > 0]
    imp = {}
    for c, d in r["test_pools"].items():
        if d["n_S1"] == 0: continue
        e = {}
        for nm in ("S2", "S3"):
            share = np.mean([tp[x][f"{nm}_matched_share"] for x in trc])
            dec = np.mean([tp[x][f"{nm}_decoys_per_S1"] for x in trc])
            e[f"{nm}_via_matched_share"] = share * d[f"{nm}_per_S1"]
            e[f"{nm}_via_decoy_rate"] = d[f"{nm}_per_S1"] - dec
        e["k_via_matched_share"] = e["S2_via_matched_share"] + e["S3_via_matched_share"]
        e["k_via_decoy_rate"] = e["S2_via_decoy_rate"] + e["S3_via_decoy_rate"]
        e["pred_k"] = pred.get(c, {}).get("pred_mean_k")
        e["pred_over_implied_share"] = e["pred_k"] / e["k_via_matched_share"] if e["pred_k"] else None
        imp[c] = e
    r["implied_vs_pred"] = imp
    log("  test predicted:", json.dumps(pred, indent=1))
    log("  implied vs predicted:", json.dumps(imp, indent=1))
    OUT["step4"] = r
    return r


def main():
    """Load everything once, run steps 2-4, dump JSON after each step."""
    t0 = time.time()
    subprocess.run("pip install -q rapidfuzz 2>&1 | tail -1", shell=True)
    files = {}
    for sp in ("train", "test"):
        for k in (1, 2, 3):
            files[f"{sp}_source{k}"] = find(f"{sp}_source{k}.tsv")
    files["train_ground_truth"] = find("train_ground_truth.tsv")
    log("files:", json.dumps(files, indent=1))
    log("all tsv under input:", [p for p in glob.glob("/kaggle/input/**/*.tsv", recursive=True) if "ber-probes" not in p])
    step2(files); json.dump(OUT, open(f"{W}/structure.json", "w"), indent=1, default=str)

    tr = tuple(add_num(read_src(files[f"train_source{k}"])) for k in (1, 2, 3))
    te = tuple(add_num(read_src(files[f"test_source{k}"])) for k in (1, 2, 3))
    gt_raw = pl.read_csv(files["train_ground_truth"], separator="\t", quote_char=None, infer_schema_length=0)
    gt_pairs = (gt_raw.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
                .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    pr = pl.read_csv(find(PROBE), separator="\t", quote_char=None, infer_schema_length=0)
    pred_pairs = (pr.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
                  .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
    log(f"train S1 {tr[0].height} S2 {tr[1].height} S3 {tr[2].height} | test S1 {te[0].height} S2 {te[1].height} "
        f"S3 {te[2].height} | gt pairs {gt_pairs.height} | probe pairs {pred_pairs.height}")

    step3(tr, te, gt_pairs, pred_pairs); json.dump(OUT, open(f"{W}/structure.json", "w"), indent=1, default=str)
    step4(tr, te, gt_raw, gt_pairs, pred_pairs); json.dump(OUT, open(f"{W}/structure.json", "w"), indent=1, default=str)
    json.dump({"runtime_s": round(time.time() - t0), "probe": PROBE}, open(f"{W}/metrics.json", "w"))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
