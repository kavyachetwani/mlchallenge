"""Language-agnostic edit-type features for (S1, candidate) pairs.

They describe HOW a candidate name / address differs from its S1 (typo, abbreviation, a word swapped
for an unrelated word, an added word that is a place name, a shifted house number), never WHICH words
differ. There are no word lists, no word odds and no embeddings. Every feature depends only on:
  - character similarity between tokens (rapidfuzz ratio, LCS subsequence, first letter),
  - token equality, token lengths, digit presence and token positions,
  - token rarity (idf) in the candidate pool of the same country (an unsupervised count; the country
    is only a grouping key for the count and is never a feature).
`cipher_check` asserts this: all features are identical after a consistent random letter
permutation, which destroys word identity but keeps spelling structure.

Inputs are the normalised fields produced by Jivansh's normalize.py (not re-implemented here):
name_core, addr_words, addr_clean, addr_nums. Tokens are split on " ".

Name alignment (per pair, vectorised over all pairs with polars):
  1. every (S1 token i, candidate token j) edge gets sim = ratio / 100 and an abbreviation flag;
  2. greedy maximum-similarity 1-to-1 matching, computed as iterated "locally dominant" edges
     (an edge that is the best remaining one for both its i and its j is taken); with a strict total
     order on edges this equals the global greedy matching. Edges with weight < 0.5 are never taken;
  3. initials: an unaligned token equal to the first letters of >= 2 consecutive unaligned tokens
     on the other side is an abbreviation ("dv" ~ "dupont valentin");
  4. unaligned tokens get a gap id (number of aligned tokens before them on their own side); a dropped
     S1 token and an added candidate token in the same gap form a semantic substitution.
Address words use the same alignment, order-free (address components are reordered), so their semantic
substitutions are min(#dropped, #added).
"""
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import LCSseq
from rapidfuzz.process import cpdist

TYPO_SIM = 0.75        # aligned, not equal, sim >= this: a typo / generator noise
ALIGN_SIM = 0.50       # below this two tokens are unrelated (never aligned unless abbreviation)
ABBR_W = 0.74          # matching weight of an abbreviation edge (below typos, above weak edges)
ABBR_LEN_RATIO = 0.6   # an abbreviation is at most this fraction of the long token's length
MAX_TOK = 16           # tokens per side kept for the alignment (longer names are truncated, logged)

NAME_FEATURES = ["n_exact", "n_sub_typo", "n_sub_weak", "n_sub_abbrev", "n_add", "n_drop", "n_sub_semantic",
                 "add_in_s1_addr", "add_in_cand_addr", "add_idf_max", "add_idf_min", "drop_idf_max", "add_len",
                 "add_is_numeric", "add_pos_prefix", "add_pos_suffix", "add_pos_middle",
                 "only_diff_is_one_semantic_sub", "only_diff_is_one_add", "only_diff_is_typos"]
ADDR_FEATURES = ["addr_n_exact", "addr_n_typo", "addr_n_add", "addr_n_drop", "addr_n_sub_semantic",
                 "hn_same_street_diff", "hn_delta_signed", "hn_delta_rel", "addr_near_identical",
                 "cat_swap_same_addr", "same_name_diff_street_same_hn"]
FEATURES = NAME_FEATURES + ADDR_FEATURES
# features that do arithmetic on house-number VALUES: invariant to a letter cipher, not to a digit cipher
NUMERIC_VALUE_FEATURES = ["hn_delta_signed", "hn_delta_rel"]


def _tokens(col, pid, side):
    """Explode a string column into (pid, pos, tok) rows; empty tokens are dropped, MAX_TOK kept per side."""
    return (pl.DataFrame({"pid": pid, "s": col})
            .with_columns(pl.col("s").fill_null("").str.split(" ").alias("tok"))
            .select("pid", "tok").explode("tok")
            .filter(pl.col("tok").is_not_null() & (pl.col("tok") != ""))
            .with_columns(pl.int_range(pl.len()).over("pid").cast(pl.Int32).alias(f"pos_{side}"))
            .filter(pl.col(f"pos_{side}") < MAX_TOK)
            .rename({"tok": f"tok_{side}"}))


def _greedy(edges):
    """Greedy max-weight 1-to-1 matching per pid as iterated locally dominant edges.
    edges: (pid, pos_a, pos_b, r) with r a strict per-pid rank (0 = best). Returns the matched edges."""
    taken = []
    e = edges.select("pid", "pos_a", "pos_b", "r")
    while e.height:
        best = e.filter((pl.col("r") == pl.col("r").min().over("pid", "pos_a")) &
                        (pl.col("r") == pl.col("r").min().over("pid", "pos_b")))
        taken.append(best)
        e = (e.join(best.select("pid", "pos_a"), on=["pid", "pos_a"], how="anti")
              .join(best.select("pid", "pos_b"), on=["pid", "pos_b"], how="anti"))
    return pl.concat(taken) if taken else e


def _align(a_col, b_col, pid, jobs, ordered):
    """Align S1 tokens (a) with candidate tokens (b) for every pair.
    Returns (matched edges with a kind, unaligned a tokens, unaligned b tokens, per-pid token counts)."""
    A = _tokens(a_col, pid, "a")
    B = _tokens(b_col, pid, "b")
    E = A.join(B, on="pid", how="inner")
    ta, tb = E["tok_a"].to_list(), E["tok_b"].to_list()
    sim = cpdist(ta, tb, scorer=fuzz.ratio, workers=jobs, dtype=np.float32) / 100.0
    lcs = cpdist(ta, tb, scorer=LCSseq.similarity, workers=jobs, dtype=np.int32)
    del ta, tb
    la = E["tok_a"].str.len_chars().to_numpy()
    lb = E["tok_b"].str.len_chars().to_numpy()
    short, long_ = np.minimum(la, lb), np.maximum(la, lb)
    first_eq = (E["tok_a"].str.slice(0, 1) == E["tok_b"].str.slice(0, 1)).to_numpy()
    abbr = first_eq & (lcs == short) & (short <= ABBR_LEN_RATIO * long_) & (short >= 1)
    eq = (E["tok_a"] == E["tok_b"]).to_numpy()
    w = np.where(abbr & ~eq, np.maximum(sim, ABBR_W), sim).astype(np.float32)
    E = E.with_columns(pl.Series("sim", sim), pl.Series("abbr", abbr), pl.Series("eq", eq), pl.Series("w", w))
    E = E.filter(pl.col("w") >= ALIGN_SIM)
    # strict total order per pid: weight desc, then positional distance, then positions (deterministic ties)
    E = E.with_columns((pl.col("pos_a") - pl.col("pos_b")).abs().alias("_d")).sort(
        ["pid", "w", "_d", "pos_a", "pos_b"], descending=[False, True, False, False, False])
    E = E.with_columns(pl.int_range(pl.len()).over("pid").alias("r"))
    M = _greedy(E).join(E.select("pid", "pos_a", "pos_b", "sim", "abbr", "eq"), on=["pid", "pos_a", "pos_b"])
    M = M.with_columns(pl.when(pl.col("eq")).then(pl.lit("exact"))
                       .when(pl.col("abbr")).then(pl.lit("abbrev"))
                       .when(pl.col("sim") >= TYPO_SIM).then(pl.lit("typo"))
                       .otherwise(pl.lit("weak")).alias("kind"))
    UA = A.join(M.select("pid", "pos_a"), on=["pid", "pos_a"], how="anti")
    UB = B.join(M.select("pid", "pos_b"), on=["pid", "pos_b"], how="anti")
    if ordered:   # initials on either side ("dv" ~ "dupont valentin"), only between unaligned tokens
        UA, UB, ini = _initials(UA, UB)
    else:
        ini = pl.DataFrame(schema={"pid": pl.Int64, "n_ini": pl.UInt32})
    return M, UA, UB, ini, A, B


def _initial_runs(U, side, kmax=5):
    """For unaligned tokens of one side: every run of k (2..kmax) consecutive positions, with the string of
    their first letters. Returns (pid, start, k, ini)."""
    U = U.sort("pid", f"pos_{side}").with_columns(pl.col(f"tok_{side}").str.slice(0, 1).alias("_f"))
    out = []
    for k in range(2, kmax + 1):
        cond = pl.lit(True)
        ini = pl.col("_f")
        for s in range(1, k):
            cond = cond & (pl.col(f"pos_{side}").shift(-s).over("pid") == pl.col(f"pos_{side}") + s)
            ini = ini + pl.col("_f").shift(-s).over("pid").fill_null("")
        out.append(U.with_columns(cond.fill_null(False).alias("_ok"), ini.alias("ini"))
                   .filter(pl.col("_ok")).select("pid", pl.col(f"pos_{side}").alias("start"),
                                                 pl.lit(k, pl.Int32).alias("k"), "ini"))
    return pl.concat(out)


def _initials(UA, UB):
    """Match an unaligned token on one side to the initials of consecutive unaligned tokens on the other.
    At most one initials match per pid and direction (they are rare); matched tokens become aligned."""
    n_ini = []
    for x, y in (("a", "b"), ("b", "a")):
        UX, UY = (UA, UB) if x == "a" else (UB, UA)
        runs = _initial_runs(UY, y)
        hit = (UX.join(runs, left_on=["pid", f"tok_{x}"], right_on=["pid", "ini"], how="inner")
               .sort("pid", f"pos_{x}", "start").unique("pid", keep="first", maintain_order=True))
        if hit.height:
            used_y = (hit.select("pid", "start", "k").with_columns(pl.int_ranges(0, "k").alias("o")).explode("o")
                      .select("pid", (pl.col("start") + pl.col("o")).cast(pl.Int32).alias(f"pos_{y}")))
            UX = UX.join(hit.select("pid", f"pos_{x}"), on=["pid", f"pos_{x}"], how="anti")
            UY = UY.join(used_y, on=["pid", f"pos_{y}"], how="anti")
        n_ini.append(hit.select("pid"))
        UA, UB = (UX, UY) if x == "a" else (UY, UX)
    ini = pl.concat(n_ini).group_by("pid").agg(pl.len().alias("n_ini"))
    return UA, UB, ini


def _gap(U, M, side):
    """Gap id of each unaligned token = number of aligned tokens before it on its own side; also whether it
    lies before the first / after the last aligned token."""
    anch = M.select("pid", pl.col(f"pos_{side}").alias("_p")).sort("pid", "_p")
    g = (U.join(anch, on="pid", how="left")
          .group_by("pid", f"pos_{side}")
          .agg((pl.col("_p") < pl.col(f"pos_{side}")).sum().alias("gap"),
               pl.col("_p").is_not_null().sum().alias("n_anch")))
    return U.join(g, on=["pid", f"pos_{side}"], how="left")


def _idf_table(pool, country_col="country", name_col="name_core"):
    """idf of name tokens per country from a candidate pool: log((N_c + 1) / (df + 1)), df = records of that
    country containing the token. Returns (grp, tok, idf) and (grp, N)."""
    t = (pool.select(pl.col(country_col).alias("grp"), pl.col(name_col).fill_null("").str.split(" ").list.unique()
                     .alias("tok"))
         .explode("tok").filter(pl.col("tok").is_not_null() & (pl.col("tok") != ""))
         .group_by("grp", "tok").agg(pl.len().alias("df")))
    n = pool.group_by(pl.col(country_col).alias("grp")).agg(pl.len().alias("N"))
    t = t.join(n, on="grp").with_columns(((pl.col("N") + 1) / (pl.col("df") + 1)).log().cast(pl.Float32).alias("idf"))
    return t.select("grp", "tok", "idf"), n


def _addr_tokens(col, pid):
    """(pid, tok) unique tokens of an address string."""
    return (pl.DataFrame({"pid": pid, "s": col}).with_columns(pl.col("s").fill_null("").str.split(" ").alias("tok"))
            .select("pid", "tok").explode("tok").filter(pl.col("tok").is_not_null() & (pl.col("tok") != "")).unique())


def _hn(nums):
    """First house number (his num0 = first token of addr_nums) and its numeric value (regex ^(\\d+))."""
    s = pl.Series(nums).fill_null("")
    num0 = s.str.split(" ").list.first().fill_null("")
    val = num0.str.extract(r"^(\d+)").cast(pl.Float64, strict=False)
    return num0, val


def edit_features(d, idf, idf_n, jobs=4, keep_tokens=False):
    """Compute all edit features for a pair frame.

    d: frame with columns grp (grouping key for the idf pool, the S1's country), a_name, b_name (name_core),
       a_addr, b_addr (addr_clean), a_words, b_words (addr_words), a_nums, b_nums (addr_nums).
    idf, idf_n: from _idf_table on the candidate pool of the same split.
    Returns a float32 frame with FEATURES columns in the row order of d (plus add_toks / drop_toks strings
    for reporting only when keep_tokens=True; they are never model features)."""
    n = d.height
    pid = np.arange(n, dtype=np.int64)
    base = pl.DataFrame({"pid": pid, "grp": d["grp"]})

    # ---------------- names ----------------
    M, UA, UB, ini, A, B = _align(d["a_name"], d["b_name"], pid, jobs, ordered=True)
    kinds = (M.group_by("pid").agg(*[(pl.col("kind") == k).sum().alias(f"_{k}")
                                     for k in ["exact", "typo", "weak", "abbrev"]]))
    UA = _gap(UA, M, "a")
    UB = _gap(UB, M, "b")
    sem = (UA.group_by("pid", "gap").agg(pl.len().alias("nd"))
           .join(UB.group_by("pid", "gap").agg(pl.len().alias("na")), on=["pid", "gap"], how="inner")
           .group_by("pid").agg(pl.min_horizontal("nd", "na").sum().alias("n_sub_semantic")))
    # idf of added / dropped tokens (unseen tokens get the idf of df = 0)
    UB = (UB.join(base, on="pid").join(idf, left_on=["grp", "tok_b"], right_on=["grp", "tok"], how="left")
            .join(idf_n, on="grp", how="left")
            .with_columns(pl.coalesce("idf", ((pl.col("N") + 1).cast(pl.Float64).log()).cast(pl.Float32)).alias("idf")))
    UA = (UA.join(base, on="pid").join(idf, left_on=["grp", "tok_a"], right_on=["grp", "tok"], how="left")
            .join(idf_n, on="grp", how="left")
            .with_columns(pl.coalesce("idf", ((pl.col("N") + 1).cast(pl.Float64).log()).cast(pl.Float32)).alias("idf")))
    # added tokens that occur in S1's / the candidate's address (city-like)
    aa = _addr_tokens(d["a_addr"], pid).rename({"tok": "tok_b"}).with_columns(pl.lit(1, pl.Int8).alias("_in_a"))
    ab = _addr_tokens(d["b_addr"], pid).rename({"tok": "tok_b"}).with_columns(pl.lit(1, pl.Int8).alias("_in_b"))
    UB = UB.join(aa, on=["pid", "tok_b"], how="left").join(ab, on=["pid", "tok_b"], how="left")
    last_b = B.group_by("pid").agg(pl.len().alias("_nb"))
    addf = (UB.group_by("pid").agg(
        pl.len().alias("n_add"),
        pl.col("_in_a").fill_null(0).sum().alias("add_in_s1_addr"),
        pl.col("_in_b").fill_null(0).sum().alias("add_in_cand_addr"),
        pl.col("idf").max().alias("add_idf_max"), pl.col("idf").min().alias("add_idf_min"),
        pl.col("tok_b").str.len_chars().max().alias("add_len"),
        pl.col("tok_b").str.contains(r"[0-9]").any().cast(pl.Int8).alias("add_is_numeric"),
        ((pl.col("n_anch") > 0) & (pl.col("gap") == 0)).sum().alias("add_pos_prefix"),
        ((pl.col("n_anch") > 0) & (pl.col("gap") == pl.col("n_anch"))).sum().alias("add_pos_suffix"),
        ((pl.col("gap") > 0) & (pl.col("gap") < pl.col("n_anch"))).sum().alias("add_pos_middle"),
        *([pl.col("tok_b").sort_by("pos_b").str.join(" ").alias("add_toks")] if keep_tokens else [])))
    dropf = UA.group_by("pid").agg(pl.len().alias("n_drop"), pl.col("idf").max().alias("drop_idf_max"),
                                   *([pl.col("tok_a").sort_by("pos_a").str.join(" ").alias("drop_toks")]
                                     if keep_tokens else []))
    f = (base.join(kinds, on="pid", how="left").join(ini, on="pid", how="left").join(sem, on="pid", how="left")
         .join(addf, on="pid", how="left").join(dropf, on="pid", how="left").sort("pid"))
    cnt = ["_exact", "_typo", "_weak", "_abbrev", "n_ini", "n_sub_semantic", "n_add", "add_in_s1_addr",
           "add_in_cand_addr", "add_is_numeric", "add_pos_prefix", "add_pos_suffix", "add_pos_middle", "n_drop", "add_len"]
    f = f.with_columns([pl.col(c).fill_null(0) for c in cnt] +
                       [pl.col(c).fill_null(-1.0) for c in ["add_idf_max", "add_idf_min", "drop_idf_max"]])
    f = f.with_columns(pl.col("_exact").alias("n_exact"), pl.col("_typo").alias("n_sub_typo"),
                       pl.col("_weak").alias("n_sub_weak"), (pl.col("_abbrev") + pl.col("n_ini")).alias("n_sub_abbrev"))
    other = pl.col("n_sub_typo") + pl.col("n_sub_weak") + pl.col("n_sub_abbrev")
    f = f.with_columns(
        ((pl.col("n_sub_semantic") == 1) & (pl.col("n_add") == 1) & (pl.col("n_drop") == 1) & (other == 0))
        .cast(pl.Int8).alias("only_diff_is_one_semantic_sub"),
        ((pl.col("n_add") == 1) & (pl.col("n_drop") == 0) & (other == 0)).cast(pl.Int8).alias("only_diff_is_one_add"),
        ((pl.col("n_add") == 0) & (pl.col("n_drop") == 0) & (pl.col("n_sub_weak") == 0)
         & ((pl.col("n_sub_typo") + pl.col("n_sub_abbrev")) >= 1)).cast(pl.Int8).alias("only_diff_is_typos"))

    # ---------------- address words (order-free) ----------------
    Ma, UAa, UBa, _, _, _ = _align(d["a_words"], d["b_words"], pid, jobs, ordered=False)
    ak = Ma.group_by("pid").agg((pl.col("kind") == "exact").sum().alias("addr_n_exact"),
                                pl.col("kind").is_in(["typo", "abbrev"]).sum().alias("addr_n_typo"))
    ad = UAa.group_by("pid").agg(pl.len().alias("addr_n_drop"))
    aad = UBa.group_by("pid").agg(pl.len().alias("addr_n_add"))
    g = (pl.DataFrame({"pid": pid}).join(ak, on="pid", how="left").join(ad, on="pid", how="left")
         .join(aad, on="pid", how="left").sort("pid").fill_null(0))
    g = g.with_columns(pl.min_horizontal("addr_n_drop", "addr_n_add").alias("addr_n_sub_semantic"))
    num_a, va = _hn(d["a_nums"])
    num_b, vb = _hn(d["b_nums"])
    hn_eq = ((num_a == num_b) & (num_a != "")).to_numpy()
    hn_missing = ((num_a == "") | (num_b == "")).to_numpy()
    va, vb = va.to_numpy(), vb.to_numpy()
    delta = np.clip(vb - va, -1e4, 1e4)
    rel = np.clip((vb - va) / np.maximum(va, 1.0), -1e3, 1e3)
    addr_diff = (g["addr_n_sub_semantic"] + g["addr_n_add"] + g["addr_n_drop"]).to_numpy()
    near = (addr_diff == 0) & (hn_eq | hn_missing)
    name_clean_ok = (f["n_add"] + f["n_drop"] + f["n_sub_weak"]).to_numpy() == 0
    out = f.select(NAME_FEATURES).with_columns(
        g["addr_n_exact"], g["addr_n_typo"], g["addr_n_add"], g["addr_n_drop"], g["addr_n_sub_semantic"],
        pl.Series("hn_same_street_diff", hn_eq & (addr_diff > 0)),
        pl.Series("hn_delta_signed", delta), pl.Series("hn_delta_rel", rel),
        pl.Series("addr_near_identical", near),
        pl.Series("cat_swap_same_addr", near & (f["n_sub_semantic"].to_numpy() >= 1)),
        pl.Series("same_name_diff_street_same_hn", name_clean_ok & hn_eq & (g["addr_n_sub_semantic"].to_numpy() >= 1)))
    out = out.select([pl.col(c).cast(pl.Float32) for c in FEATURES])
    if keep_tokens:
        out = out.with_columns(f["add_toks"].fill_null(""), f["drop_toks"].fill_null(""))
    assert out.height == n
    return out


# ---------------------------------------------------------------- word-identity independence
def _cipher_map(rng, alphabet):
    """A random bijection of the given alphabet as a str.translate table."""
    perm = list(alphabet)
    rng.shuffle(perm)
    return str.maketrans(alphabet, "".join(perm))


def _apply(s, table):
    """Apply a translate table to a polars string Series (via Python; used on the check sample only)."""
    return pl.Series(s.name, [None if x is None else x.translate(table) for x in s.to_list()], dtype=pl.Utf8)


def cipher_check(d, pool, jobs=4, seed=0, atol=0.0):
    """Assert the features do not depend on word identity.
    (1) letter cipher: a random permutation of a-z applied to every string of both sides and of the idf pool
        -> EVERY feature must be identical;
    (2) digit cipher: a random permutation of 0-9 -> every feature except the house-number arithmetic
        (NUMERIC_VALUE_FEATURES) must be identical.
    Returns a dict of the max absolute difference per feature for each cipher."""
    rng = np.random.default_rng(seed)
    cols = ["a_name", "b_name", "a_addr", "b_addr", "a_words", "b_words", "a_nums", "b_nums"]
    idf0, n0 = _idf_table(pool)
    f0 = edit_features(d, idf0, n0, jobs)
    res = {}
    for tag, table, skip in (("letters", _cipher_map(rng, "abcdefghijklmnopqrstuvwxyz"), []),
                             ("digits", _cipher_map(rng, "0123456789"), NUMERIC_VALUE_FEATURES)):
        dc = d.with_columns([_apply(d[c], table) for c in cols])
        pc = pool.with_columns(_apply(pool["name_core"], table))
        idf1, n1 = _idf_table(pc)
        f1 = edit_features(dc, idf1, n1, jobs)
        diff = {c: float(np.nanmax(np.abs(f0[c].to_numpy() - f1[c].to_numpy()))) if f0.height else 0.0
                for c in FEATURES}
        nan_mis = {c: int((np.isnan(f0[c].to_numpy()) != np.isnan(f1[c].to_numpy())).sum()) for c in FEATURES}
        bad = [c for c in FEATURES if c not in skip and (diff[c] > atol or nan_mis[c])]
        res[tag] = {"max_abs_diff": diff, "nan_mismatch": nan_mis, "violations": bad}
        assert not bad, f"{tag} cipher changed features {bad}: word-identity dependence"
    return res
