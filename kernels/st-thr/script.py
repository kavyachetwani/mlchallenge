"""st-thr (CPU): state-dependent thresholds for US/India, PROXY mode, test by delta editing of the submitted file.

Idea: one threshold for every candidate is not optimal for macro F0.5. The value of adding one more candidate depends
on the S1's state (how many confident matches it already has) and on the candidate's rank among the uncertain rest.

1. Proxy blend on CLEAN validation (dec val S1 minus every S1 in ber-ce-data / ber-ce-data2): dec p + ber-ce-base2 CE,
   logit w 0.6, exclusivity (each record keeps its best S1), thr 0.75 -> reproduce 0.98942.
2. Decoder t(k, r): per S1, candidates sorted by blended p; confident = p >= 0.95 (always accepted); k = # confident
   (bucket 0/1/2/3+); r = rank among the rest (1st/2nd/3rd+); accept greedily while p >= t(k, r), stop at the first
   reject. k cannot change while decoding: t <= 0.95 accepts every confident pair and a rest pair is < 0.95.
   Variants: V1 = t(k, r); V2 = t(k_own, k_other, r) with k_own = confident matches in the candidate's own source (S2/S3),
   k_other in the other one; each shared or per country (country only selects the table).
3. Coordinate descent over t in {0.50..0.95} on half A (md5(s1) split), evaluated on half B, and swapped.
   GATE: both halves improve, mean >= +0.0002, singleton accuracy not worse by > 0.0005 (else refit with t(k=0, .)
   frozen at 0.75).
4. If the gate passes: refit on all clean val; test = DELTA EDITING of matching_results_avg_ce4_v2h.tsv (US/India
   only): proxy test p = dec-test3 p + base2 test band; k = submitted accepted pairs with proxy p >= 0.95; ADD a pair
   the submitted file rejected when the table accepts it and thr 0.75 would not (record unclaimed in the submitted file,
   proxy argmax S1, in the candidate file); REMOVE an accepted pair when thr 0.75 accepts it and the table does not.
   France rows byte-identical. Official validator (--check-ids), diff_report.json. NOT submitted.
Writes progress.log, metrics.json (always), cv_report.json, tables.json, diff_report.json, ST_THR.tsv (if gate passes).
"""
import glob, hashlib, json, os, subprocess, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started", "mode": "PROXY"}
EPS = 1e-6
W_BLEND, THR_BASE, CONF = 0.6, 0.75, 0.95
GRID = [round(0.50 + 0.05 * i, 2) for i in range(10)]
COUNTRIES = ["US", "India"]
SUBMITTED = "matching_results_avg_ce4_v2h.tsv"
CANDIDATES = "candidate_pairs_avg_ce4_v2.tsv"
# number of k-state cells per variant (x3 rank buckets)
N_STATE = {"V1": 4, "V2": 6}


def log(*a):
    """Timestamped progress line with peak RSS, to stdout and progress.log."""
    import resource
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(name, owner_slug):
    """Unique /kaggle/input path of file `name` inside the mounted input `owner_slug`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if f"/{owner_slug}/" in p)
    assert len(h) == 1, (name, owner_slug, h)
    return h[0]


def lg(c):
    """Clipped logit of a probability column."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def blend(df, w=W_BLEND):
    """Logit blend sigmoid(w logit(p) + (1-w) logit(ce)) where the CE scored the pair; p elsewhere -> column q."""
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg("ce"))).exp())
    return df.with_columns(pl.when(pl.col("ce").is_null()).then(pl.col("p")).otherwise(b).alias("q")).drop("ce")


def read_ce(path):
    """CE scores (s1, m, ce) from a CE kernel output (column name checked)."""
    sch = pl.read_parquet_schema(path)
    col = "ce" if "ce" in sch else [c for c, t in sch.items() if c not in ("s1", "m") and t.is_float()][0]
    log("CE file", path, "schema", dict(sch), "-> using", col)
    return pl.read_parquet(path, columns=["s1", "m", col]).rename({col: "ce"}).unique(["s1", "m"], keep="last")


def read_lists(path, col):
    """Explode an id-list TSV into (s1, m) pairs (list order kept in column `pos`)."""
    df = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    return (df.select(pl.col("source1_entity_id").alias("s1"), pl.col(col).str.split(",").alias("m"))
            .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")))


def exclusive(df, col="q"):
    """Exclusivity exactly as the base decoder: each record keeps only the S1(s) with its maximum score."""
    return df.filter(pl.col(col) == pl.col(col).max().over("m"))


# ------------------------------------------------------------------------------------------------ decoder core
def state_features(df, pcol, conf_col=None, rest_col=None):
    """Sort each S1's candidates by pcol (desc) and add the decoding state.

    conf: confident pair (default pcol >= 0.95), counted in k and always kept; rest: pair the table decides
    (default: not confident). k / k_s2 / k_s3 = confident pairs per S1 (all / by the candidate record's source);
    r = 1-based rank among the rest; cell_V1 = (min(k,3), min(r,3)); cell_V2 = (min(k_own,2), min(k_other,1), min(r,3)).
    """
    d = df.with_columns(pl.col(pcol).alias("_p"))
    d = d.with_columns((pl.col(conf_col) if conf_col else pl.col("_p") >= CONF).alias("conf"))
    d = d.with_columns((pl.col(rest_col) if rest_col else ~pl.col("conf")).alias("rest"))
    d = d.sort(["s1", "_p"], descending=[False, True])
    d = d.with_columns(pl.col("conf").cast(pl.Int32).sum().over("s1").alias("k"),
                       (pl.col("conf") & (pl.col("src") == 2)).cast(pl.Int32).sum().over("s1").alias("k_s2"),
                       (pl.col("conf") & (pl.col("src") == 3)).cast(pl.Int32).sum().over("s1").alias("k_s3"),
                       pl.col("rest").cast(pl.Int32).cum_sum().over("s1").alias("r"))
    rb = pl.min_horizontal(pl.col("r"), pl.lit(3)) - 1
    k_own = pl.when(pl.col("src") == 2).then(pl.col("k_s2")).otherwise(pl.col("k_s3"))
    k_oth = pl.col("k") - k_own
    return d.with_columns((pl.min_horizontal(pl.col("k"), pl.lit(3)) * 3 + rb).clip(0).alias("cell_V1"),
                          ((pl.min_horizontal(k_own, pl.lit(2)) * 2 + pl.min_horizontal(k_oth, pl.lit(1))) * 3 + rb).clip(0).alias("cell_V2"),
                          pl.col("country").replace_strict({c: i for i, c in enumerate(COUNTRIES)}, default=-1).alias("cidx"))


def table_cells(cell, cidx, variant, per_country):
    """Index into a (flattened) threshold table for each pair."""
    n = N_STATE[variant] * 3
    return cidx * n + cell if per_country else cell


def greedy_accept(gstart, q, thr, rest, conf):
    """Greedy decode on rows sorted by S1 then score desc: conf rows kept; rest rows kept while q >= thr, stopping at
    the first rejected rest row of the S1. gstart: row index of each row's S1 group start."""
    ok = q >= thr
    rej = (rest & ~ok).astype(np.int64)
    before = np.cumsum(rej) - rej                      # rejected rest rows strictly before this row (global)
    before = before - before[gstart]                   # ... within this S1
    return conf | (rest & ok & (before == 0))


def group_starts(s1_sorted):
    """For rows sorted by S1: index of the first row of each row's S1."""
    n = len(s1_sorted)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.r_[True, s1_sorted[1:] != s1_sorted[:-1]]
    first = np.flatnonzero(new)
    return first[np.cumsum(new) - 1]


def apply_state_thresholds(df, table, variant, per_country, pcol="q", repl_col=None, conf_col=None, rest_col=None):
    """Decode a pair frame (s1, m, pcol, src, country[, repl_col][, conf_col, rest_col]) with the table t(state, r).

    repl_col (optional): replacement probabilities (e.g. a better model for band pairs); where not null they replace
    pcol BEFORE sorting, state counting and thresholding. Returns the frame sorted by S1/score with columns conf, rest,
    k, r, cell_*, p_eff and acc_new (True = kept: confident pairs and rest pairs the table accepts).
    """
    d = df.with_columns((pl.coalesce(repl_col, pcol) if repl_col and repl_col in df.columns else pl.col(pcol)).alias("p_eff"))
    d = state_features(d, "p_eff", conf_col, rest_col)
    s1 = d["s1"].to_numpy()
    cells = table_cells(d[f"cell_{variant}"].to_numpy(), d["cidx"].to_numpy(), variant, per_country)
    rest = d["rest"].to_numpy(); conf = d["conf"].to_numpy()
    thr = np.where(rest, np.asarray(table)[np.clip(cells, 0, None)], 2.0)
    acc = greedy_accept(group_starts(s1), d["p_eff"].to_numpy(), thr, rest, conf)
    return d.with_columns(pl.Series("acc_new", acc))


# ------------------------------------------------------------------------------------------------ validation
class Evaluator:
    """Fast macro F0.5 of a threshold table on a set of S1 (numpy; pairs pre-sorted by S1 / score)."""

    def __init__(self, d, sids, nt, cidx_s1, keep_s1):
        """d: state_features frame restricted to the S1 subset (with y, sid); keep_s1: boolean mask over all S1."""
        self.sid = d["sid"].to_numpy(); self.q = d["_p"].to_numpy(); self.y = d["y"].to_numpy()
        self.rest = d["rest"].to_numpy(); self.conf = d["conf"].to_numpy()
        self.gs = group_starts(self.sid)
        self.cell = {v: d[f"cell_{v}"].to_numpy() for v in N_STATE}; self.cidx = d["cidx"].to_numpy()
        self.N = len(nt); self.nt = nt; self.keep = keep_s1; self.cidx_s1 = cidx_s1

    def accept(self, table, variant, per_country):
        """Kept mask for a table."""
        c = table_cells(self.cell[variant], self.cidx, variant, per_country)
        thr = np.where(self.rest, np.asarray(table)[c], 2.0)
        return greedy_accept(self.gs, self.q, thr, self.rest, self.conf)

    def score(self, acc):
        """Per-S1 F0.5 array (all S1 index space) and aggregates over the kept S1."""
        npred = np.bincount(self.sid, weights=acc, minlength=self.N)
        tp = np.bincount(self.sid, weights=acc & self.y, minlength=self.N)
        nt = self.nt
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where((nt == 0) & (npred == 0), 1.0,
                         np.where(tp == 0, 0.0, 1.25 * tp / (1.25 * tp + 0.25 * (nt - tp) + (npred - tp))))
        k = self.keep
        out = {"f05": float(f[k].mean()), "singleton_acc": float(f[k & (nt == 0)].mean()), "matched_f05": float(f[k & (nt > 0)].mean()),
               "pairs": int(acc.sum())}
        for i, c in enumerate(COUNTRIES):
            out[c] = float(f[k & (self.cidx_s1 == i)].mean())
        return out, f

    def f05(self, table, variant, per_country):
        """Macro F0.5 of a table over the kept S1."""
        return self.score(self.accept(table, variant, per_country))[0]["f05"]


def coord_descent(ev, variant, per_country, frozen_k0=False, passes=4):
    """Coordinate descent of the threshold table on an evaluator (start: all cells at the base threshold)."""
    n = N_STATE[variant] * 3 * (len(COUNTRIES) if per_country else 1)
    T = np.full(n, THR_BASE)
    c_all = table_cells(ev.cell[variant], ev.cidx, variant, per_country)
    used = set(np.unique(c_all[ev.rest]).tolist())
    k0 = {c for c in range(n) if (c % (N_STATE[variant] * 3)) // 3 == 0}   # V1: k = 0; V2: k_own = 0 and k_other = 0
    best = ev.f05(T, variant, per_country)
    for _ in range(passes):
        changed = False
        for c in range(n):
            if c not in used or (frozen_k0 and c in k0):
                continue
            for g in GRID:
                if g == T[c]:
                    continue
                T2 = T.copy(); T2[c] = g
                f = ev.f05(T2, variant, per_country)
                if f > best + 1e-9:
                    best, T, changed = f, T2, True
        if not changed:
            break
    return T, best


def cmp_report(ev, T, variant, per_country):
    """Held-out comparison of a table vs the base threshold on one evaluator."""
    base, fb = ev.score(ev.accept(np.full(len(T), THR_BASE), variant, per_country))
    acc_b = ev.accept(np.full(len(T), THR_BASE), variant, per_country)
    acc_n = ev.accept(T, variant, per_country)
    new, fn = ev.score(acc_n)
    r = {"base": {k: round(v, 6) for k, v in base.items()}, "new": {k: round(v, 6) for k, v in new.items()}}
    r["delta"] = {k: round(new[k] - base[k], 6) for k in base if k != "pairs"}
    r["pairs_added"] = int((acc_n & ~acc_b).sum()); r["pairs_removed"] = int((acc_b & ~acc_n).sum())
    r["S1_F_changed"] = int((np.abs(fn - fb) > 0)[ev.keep].sum())
    return r


def fmt_table(T, variant, per_country):
    """Readable table: {country or 'all': {state: [t(r=1), t(r=2), t(r=3+)]}}."""
    names = {"V1": ["k0", "k1", "k2", "k3+"], "V2": ["own0_oth0", "own0_oth1+", "own1_oth0", "own1_oth1+", "own2+_oth0", "own2+_oth1+"]}[variant]
    out = {}
    for ci, c in enumerate(COUNTRIES if per_country else ["all"]):
        base = ci * N_STATE[variant] * 3
        out[c] = {nm: [float(T[base + s * 3 + r]) for r in range(3)] for s, nm in enumerate(names)}
    return out


def validation():
    """Steps 1-3 (+ the full-val refit of step 4). Returns the chosen table spec or None if the gate fails."""
    dd = find("train_ground_truth.tsv", "train").rsplit("/", 2)[0]
    rd = lambda p, c: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=c)
    va = pl.read_parquet(find("val_scores.parquet", "ber-dec-train"), columns=["s1", "m", "y", "p"])
    ce = read_ce(find("ce_val.parquet", "ber-ce-base2"))
    n0 = va.height
    va = va.join(ce, on=["s1", "m"], how="left"); assert va.height == n0
    log("val pairs", va.height, "with base2 CE", va["ce"].is_not_null().sum())
    seen = pl.concat([pl.read_parquet(find("train.parquet", d), columns=["s1"]) for d in ("ber-ce-data", "ber-ce-data2")]).unique()
    trc = rd(f"{dd}/train/train_source1.tsv", ["entity_id", "country"]).rename({"entity_id": "s1"})
    s2 = rd(f"{dd}/train/train_source2.tsv", ["entity_id"]).rename({"entity_id": "m"}).with_columns(pl.lit(2, pl.Int8).alias("src"))
    ids = va.select("s1").unique().join(seen, on="s1", how="anti").join(trc, on="s1").sort("s1")
    va = blend(va.join(ids.select("s1"), on="s1"))
    gt = pl.read_csv(f"{dd}/train/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
    truth = (gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
             .filter(pl.col("m").is_not_null() & (pl.col("m") != "")).join(ids.select("s1"), on="s1").unique())
    log("clean val S1", ids.height, "pairs", va.height, "truth pairs", truth.height, "countries", ids["country"].value_counts().to_dicts())
    ids = ids.with_columns(pl.int_range(pl.len()).alias("sid"),
                           pl.col("s1").map_elements(lambda s: hashlib.md5(s.encode()).digest()[0] & 1, return_dtype=pl.Int8).alias("half"))
    nt = ids.join(truth.group_by("s1").agg(pl.len().alias("nt")), on="s1", how="left").sort("sid")["nt"].fill_null(0).to_numpy()
    cidx_s1 = ids["country"].replace_strict({c: i for i, c in enumerate(COUNTRIES)}, default=-1).to_numpy()
    half = ids["half"].to_numpy()
    # base decode (reproduction): exclusivity then thr 0.75
    ex = exclusive(va).join(truth.with_columns(pl.lit(True).alias("yt")), on=["s1", "m"], how="left").with_columns(pl.col("yt").fill_null(False))
    log("after exclusivity", ex.height, "| y vs truth agreement", round(float((ex["y"].cast(pl.Boolean) == ex["yt"]).mean()), 6))
    ex = ex.with_columns(pl.col("yt").alias("y")).drop("yt")
    ex = ex.join(ids.select("s1", "sid", "country"), on="s1").join(s2, on="m", how="left").with_columns(pl.col("src").fill_null(3))
    d = state_features(ex, "q")
    log("state cells: k distribution", d.group_by("k").len().sort("k").to_dicts()[:6], "| rest pairs", int(d["rest"].sum()))
    allk = np.ones(len(nt), bool)
    ev_all = Evaluator(d, ids, nt, cidx_s1, allk)
    base_all, _ = ev_all.score(ev_all.accept(np.full(12, THR_BASE), "V1", False))
    M["reproduction"] = {k: round(v, 6) for k, v in base_all.items()}
    M["clean_val_S1"] = ids.height
    log("REPRODUCTION base proxy thr 0.75:", M["reproduction"], "(target 0.98942)")
    # cross-fit
    evs = {}
    for h in (0, 1):
        keep = half == h
        dh = d.filter(pl.col("sid").is_in(np.flatnonzero(keep).tolist()))
        evs[h] = Evaluator(dh, ids, nt, cidx_s1, keep)
        log(f"half {'AB'[h]}: S1 {int(keep.sum())} pairs {dh.height}")
    rep = {}
    for variant in ("V1", "V2"):
        for pc in (False, True):
            name = f"{variant}{'_country' if pc else '_shared'}"
            rep[name] = {}
            for fit_h in (0, 1):
                T, fin = coord_descent(evs[fit_h], variant, pc)
                r = cmp_report(evs[1 - fit_h], T, variant, pc)
                r["fit_in_sample_f05"] = round(fin, 6); r["table"] = fmt_table(T, variant, pc)
                rep[name][f"fit{'AB'[fit_h]}_eval{'AB'[1 - fit_h]}"] = r
                log(name, f"fit {'AB'[fit_h]} -> eval {'AB'[1 - fit_h]}: delta", r["delta"], "added", r["pairs_added"], "removed", r["pairs_removed"])
            ds = [rep[name][k]["delta"]["f05"] for k in rep[name]]
            rep[name]["mean_delta"] = round(float(np.mean(ds)), 6)
    json.dump(rep, open(f"{W}/cv_report.json", "w"), indent=1)
    M["cv"] = {k: {"mean_delta": v["mean_delta"], **{h: v[h]["delta"] for h in v if h != "mean_delta"}} for k, v in rep.items()}
    # gate on the variant with the best mean held-out delta
    name = max(rep, key=lambda k: rep[k]["mean_delta"])
    variant, pc = name.split("_")[0], name.endswith("country")

    def gate(rr):
        """Gate on a variant's two held-out reports."""
        hs = [rr[k] for k in rr if k != "mean_delta"]
        dl = [h["delta"]["f05"] for h in hs]; ds = [h["delta"]["singleton_acc"] for h in hs]
        return {"both_halves_improve": all(x > 0 for x in dl), "mean_delta": round(float(np.mean(dl)), 6),
                "mean_ge_0.0002": float(np.mean(dl)) >= 0.0002, "singleton_ok": all(x >= -0.0005 for x in ds),
                "singleton_deltas": ds, "half_deltas": dl}

    g = gate(rep[name]); frozen = False
    log("GATE candidate", name, g)
    if g["both_halves_improve"] and g["mean_ge_0.0002"] and not g["singleton_ok"]:
        rr = {}
        for fit_h in (0, 1):
            T, _ = coord_descent(evs[fit_h], variant, pc, frozen_k0=True)
            rr[f"fit{'AB'[fit_h]}_eval{'AB'[1 - fit_h]}"] = cmp_report(evs[1 - fit_h], T, variant, pc)
        g = gate(rr); frozen = True; rep[name + "_k0frozen"] = rr
        log("GATE with t(k=0,.) frozen at base", g)
        json.dump(rep, open(f"{W}/cv_report.json", "w"), indent=1)
    g["passed"] = bool(g["both_halves_improve"] and g["mean_ge_0.0002"] and g["singleton_ok"])
    M["gate"] = {"variant": name, "k0_frozen": frozen, **g}
    log("GATE", "PASS" if g["passed"] else "FAIL", M["gate"])
    if not g["passed"]:
        return None
    T, fin = coord_descent(ev_all, variant, pc, frozen_k0=frozen)
    r = cmp_report(ev_all, T, variant, pc)
    M["full_refit"] = {"in_sample": r["delta"], "pairs_added": r["pairs_added"], "pairs_removed": r["pairs_removed"], "table": fmt_table(T, variant, pc)}
    json.dump({"variant": variant, "per_country": pc, "k0_frozen": frozen, "table_flat": T.tolist(), "table": fmt_table(T, variant, pc),
               "grid": GRID, "conf": CONF, "base_thr": THR_BASE, "w": W_BLEND}, open(f"{W}/tables.json", "w"), indent=1)
    log("full-val refit", M["full_refit"])
    return T, variant, pc


# ------------------------------------------------------------------------------------------------ test
def test_build(T, variant, pc):
    """Step 4: delta-edit the submitted file's US/India rows with the fitted table (France byte-identical)."""
    tdir = find("test_source1.tsv", "test").rsplit("/", 1)[0]
    rd = lambda p, c: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=c)
    tec = rd(f"{tdir}/test_source1.tsv", ["entity_id", "country"]).rename({"entity_id": "s1"})
    usin = tec.filter(pl.col("country").is_in(COUNTRIES))
    s2 = rd(f"{tdir}/test_source2.tsv", ["entity_id"]).rename({"entity_id": "m"}).with_columns(pl.lit(2, pl.Int8).alias("src"))
    sub_path = find(SUBMITTED, "ber-france-v2"); cand_path = find(CANDIDATES, "ber-france-v2")
    raw = open(sub_path, encoding="utf-8", newline="").readlines()
    sub = read_lists(sub_path, "matched_entity_ids")
    cand = read_lists(cand_path, "candidate_entity_ids").unique()
    log("test S1", tec.height, "US/India", usin.height, "| submitted pairs", sub.height, "candidate pairs", cand.height)
    ts = pl.read_parquet(find("test_scores.parquet", "ber-dec-test3"), columns=["s1", "m", "p"]).unique(["s1", "m"])
    ce = read_ce(find("ce_test.parquet", "ber-ce-base2"))
    ts = blend(ts.join(ce, on=["s1", "m"], how="left"))
    log("proxy test pairs", ts.height, "with base2 CE", ce.height)
    ex = exclusive(ts).join(usin, on="s1")                     # proxy argmax S1 of each record, US/India S1 only
    owner = sub.select("m", pl.col("s1").alias("owner")).unique("m", keep="first")
    ex = (ex.join(sub.select("s1", "m").with_columns(pl.lit(True).alias("in_sub")), on=["s1", "m"], how="left")
            .with_columns(pl.col("in_sub").fill_null(False))
            .join(owner, on="m", how="left").join(s2, on="m", how="left").with_columns(pl.col("src").fill_null(3))
            .join(cand.with_columns(pl.lit(True).alias("in_cand")), on=["s1", "m"], how="left").with_columns(pl.col("in_cand").fill_null(False)))
    ex = ex.with_columns((pl.col("in_sub") & (pl.col("q") >= CONF)).alias("conf_t"), (pl.col("q") < CONF).alias("rest_t"))
    d = apply_state_thresholds(ex, T, variant, pc, pcol="q", conf_col="conf_t", rest_col="rest_t")
    d = d.with_columns((pl.col("q") >= THR_BASE).alias("acc_base"))
    add = d.filter(pl.col("rest") & pl.col("acc_new") & ~pl.col("acc_base") & ~pl.col("in_sub") & pl.col("owner").is_null())
    n_add_all = add.height
    add = add.filter(pl.col("in_cand")).unique("m", keep="first")
    rem = d.filter(pl.col("rest") & ~pl.col("acc_new") & pl.col("acc_base") & pl.col("in_sub"))
    log("delta: add", add.height, f"(before candidate/dup filter {n_add_all})", "remove", rem.height)
    new_usin = pl.concat([sub.join(usin.select("s1"), on="s1").join(rem.select("s1", "m"), on=["s1", "m"], how="anti"), add.select("s1", "m")])
    changed = set(add["s1"].to_list()) | set(rem["s1"].to_list())
    # rewrite only the changed US/India rows: original order minus removed, added appended
    remset = set(zip(rem["s1"].to_list(), rem["m"].to_list()))
    adds = {}
    for s, m in add.select("s1", "m").iter_rows():
        adds.setdefault(s, []).append(m)
    path = f"{W}/ST_THR.tsv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        for i, line in enumerate(raw):
            s = line.split("\t", 1)[0]
            if i == 0 or s not in changed:
                f.write(line); continue
            ms = [m for m in line.rstrip("\n").split("\t")[1].split(",") if m and (s, m) not in remset] + adds.get(s, [])
            f.write(f"{s}\t{','.join(ms)}\n")
    newl = open(path, encoding="utf-8", newline="").readlines()
    fr = set(tec.filter(~pl.col("country").is_in(COUNTRIES))["s1"].to_list())
    assert len(newl) == len(raw)
    fr_identical = all(a == b for a, b in zip(raw, newl) if a.split("\t", 1)[0] in fr)
    val = find("validate_submission.py", "ml-challenge")
    rc = subprocess.run(f"python3 {val} --matching {path} --candidate {cand_path} --test-dir {tdir} --check-ids",
                        shell=True, capture_output=True, text=True)
    log("validator rc", rc.returncode, rc.stdout[-600:], rc.stderr[-300:])
    before = sub.join(usin, on="s1"); after = new_usin.join(usin, on="s1")
    rep = {"pairs_added": add.height, "pairs_removed": rem.height, "adds_dropped_not_in_candidates_or_dup": n_add_all - add.height,
           "S1_changed": {c: len([s for s in changed if s in set(usin.filter(pl.col("country") == c)["s1"].to_list())]) for c in COUNTRIES},
           "France_rows_byte_identical": fr_identical, "validator": "PASS" if rc.returncode == 0 else "FAIL",
           "validator_tail": rc.stdout[-600:], "no_proxy_score_pairs_unchanged": sub.join(usin, on="s1").join(ts.select("s1", "m"), on=["s1", "m"], how="anti").height}
    for c in COUNTRIES:
        n = usin.filter(pl.col("country") == c).height
        b = before.filter(pl.col("country") == c); a = after.filter(pl.col("country") == c)
        rep[c] = {"matches_per_S1_before": round(b.height / n, 5), "matches_per_S1_after": round(a.height / n, 5),
                  "empty_before": round(1 - b["s1"].n_unique() / n, 6), "empty_after": round(1 - a["s1"].n_unique() / n, 6),
                  "added": add.join(usin.filter(pl.col("country") == c), on="s1").height, "removed": rem.join(usin.filter(pl.col("country") == c), on="s1").height}
    rep["added_q_quantiles"] = [round(float(x), 4) for x in np.quantile(add["q"].to_numpy(), [0, .25, .5, .75, 1])] if add.height else []
    rep["removed_q_quantiles"] = [round(float(x), 4) for x in np.quantile(rem["q"].to_numpy(), [0, .25, .5, .75, 1])] if rem.height else []
    rep["added_by_k_r"] = add.group_by("k", "r").len().sort("k", "r").to_dicts()[:30]
    rep["removed_by_k_r"] = rem.group_by("k", "r").len().sort("k", "r").to_dicts()[:30]
    json.dump(rep, open(f"{W}/diff_report.json", "w"), indent=1, default=str)
    M["test"] = {k: v for k, v in rep.items() if k != "validator_tail"}
    log("diff_report", M["test"])


def main():
    """Validation (steps 1-3), then the test build (step 4) if the gate passes."""
    res = validation()
    if res is None:
        M["status"] = "ok_gate_failed"; return
    test_build(*res)
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
