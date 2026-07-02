"""Stage-3 stacker over the uncertain band of Jivansh's dec two-stage model (shared code for s3-repro / s3-cv / s3-test).

Inputs are score tables only (no text, no country as a feature, no ids as features):
  stage-2 p       CFG["s2"] source: val_scores (s1, m, y, p) + test_scores (s1, m, p)  <- single switch for Path C
  small CE        jvmusic/ber-cescore-dec  work/ce_val.parquet, work/ce_test.parquet   (model trained on ber-ce-data)
  base CE         jvmusic/ber-ce-base2     work/ce_val.parquet, work/ce_test.parquet   (ber-ce-base continued on
                                                                                         ber-ce-data2 -> data + data2 S1)
  French CE       jvmusic/ber-ce-fr-train  work/ce_test.parquet (France test band only; override, never a feature)
His src/ber (unmodified) supplies decode (exclusivity + threshold), macro_f05 and write_id_lists.

CLEAN validation = validation S1 minus every S1 any used CE trained on (ber-ce-data [+ ber-ce-data2]).
"""
import glob, json, os, resource, sys, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
BAND = (0.02, 0.998)
EPS = 1e-6
_LOGF = None
# stage-2 score sources: name -> (val glob, test glob). Path C adds an entry and flips CFG["s2"].
S2_SOURCES = {
    "dec": ("notebooks/jvmusic/ber-dec-train/**/val_scores.parquet", "notebooks/jvmusic/ber-dec-test/**/test_scores.parquet"),
    "edit": ("notebooks/kavyachetwani/edit-dec-train/**/val_scores.parquet", "notebooks/kavyachetwani/edit-dec-test/**/test_scores.parquet"),
}
CE_SOURCES = {    # name -> (kernel dir, [ber-ce-data* datasets whose train.parquet S1 the model saw])
    "ces": ("ber-cescore-dec", ["ber-ce-data"]),
    "ceb": ("ber-ce-base2", ["ber-ce-data", "ber-ce-data2"]),
}


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    global _LOGF
    if _LOGF is None:
        _LOGF = open(f"{W}/progress.log", "a")
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    _LOGF.write(line + "\n"); _LOGF.flush()


def find(pattern, required=True):
    """Unique path under /kaggle/input for a recursive glob (error if required and missing/ambiguous)."""
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    hits = sorted(set(hits))
    if required and len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: {hits}")
    return hits[0] if hits else None


def setup_his_code(blob):
    """Extract his unmodified src/ber from the embedded tarball and import it."""
    import base64, io, subprocess, tarfile
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz").extractall(W)
    subprocess.run("pip install -q sparse_dot_topn indic_transliteration rapidfuzz polars xgboost scikit-learn >/dev/null 2>&1", shell=True)
    sys.path.insert(0, f"{W}/code/src")
    import ber.pipeline, ber.metric, ber.io  # noqa: F401
    log("his src/ber imported from", ber.pipeline.__file__)


def lg(c):
    """Polars logit of a probability column, clipped like his blend.py."""
    x = pl.col(c).clip(EPS, 1 - EPS)
    return (x / (1 - x)).log()


def sig(x):
    """numpy sigmoid."""
    return 1 / (1 + np.exp(-x))


def assert_unique(df, name):
    """No duplicate (s1, m) pairs."""
    n, u = df.height, df.select("s1", "m").unique().height
    assert n == u, f"{name}: {n - u} duplicate (s1, m)"


def load_ce(name, split):
    """CE scores (s1, m, <name>) from a kernel's work dir, split in {val, test}."""
    kdir, _ = CE_SOURCES[name]
    p = find(f"notebooks/jvmusic/{kdir}/**/ce_{split}.parquet")
    d = pl.read_parquet(p, columns=["s1", "m", "ce"]).rename({"ce": name})
    assert_unique(d, f"{name} {split}")
    log(f"CE {name} {split}: {p} rows {d.height} NaN {d[name].null_count()}")
    return d


def ce_train_s1(names):
    """Union of S1 that the given CEs trained on (from ber-ce-data*/train.parquet)."""
    sets = []
    for ds in sorted({d for n in names for d in CE_SOURCES[n][1]}):
        p = find(f"datasets/jvmusic/{ds}/**/train.parquet")
        s = pl.read_parquet(p, columns=["s1"]).unique()
        log(f"CE training S1 from {ds}: {s.height}")
        sets.append(s)
    return pl.concat(sets).unique() if sets else pl.DataFrame({"s1": []}, schema={"s1": pl.Utf8})


def train_country():
    """Train S1 -> country (reporting breakdown only, never a feature)."""
    from ber.io import find_dataset_dir, read_source
    dd = find_dataset_dir(os.path.dirname(os.path.dirname(find("dataset/train/train_ground_truth.tsv"))))
    return read_source(os.path.join(dd, "train", "train_source1.tsv")).select(pl.col("entity_id").alias("s1"), "country"), dd


def load_val(s2="dec", ces=("ces", "ceb")):
    """Validation pairs (s1, m, y, p, <ce...>) + clean S1 ids + truth. CE non-null exactly on the band."""
    from ber.io import read_ground_truth
    va = pl.read_parquet(find(S2_SOURCES[s2][0]), columns=["s1", "m", "y", "p"])
    assert_unique(va, "val_scores")
    log(f"val_scores ({s2}) rows {va.height} S1 {va['s1'].n_unique()} pos rate {va['y'].mean():.4f}")
    for c in ces:
        n0 = va.height
        va = va.join(load_ce(c, "val"), on=["s1", "m"], how="left")
        assert va.height == n0
        band = (pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1])
        nb = va.filter(band).height; hit = va.filter(pl.col(c).is_not_null()).height
        miss = va.filter(band & pl.col(c).is_null()).height; out = va.filter(~band & pl.col(c).is_not_null()).height
        log(f"  join {c}: band pairs {nb}, with CE {hit}, band missing CE {miss}, CE outside band {out}")
    tr_c, dd = train_country()
    excl = ce_train_s1(ces)
    ids_all = va.select("s1").unique()
    ids = ids_all.join(excl, on="s1", how="anti")
    log(f"val S1 {ids_all.height}; seen by CE training {ids_all.height - ids.height}; CLEAN {ids.height}")
    assert ids.join(excl, on="s1").height == 0, "CE-training S1 in the clean set"
    ids = ids.join(tr_c, on="s1", how="left")
    assert ids["country"].null_count() == 0
    va = va.join(ids.select("s1"), on="s1")
    truth = read_ground_truth(dd).join(ids.select("s1"), on="s1")
    log(f"clean val pairs {va.height}, truth edges {truth.height}, singletons {ids.height - truth['s1'].n_unique()}")
    return va, ids, truth


def blend_logit(df, ce, w):
    """His blend: band pairs (CE present) -> sigmoid(w*logit(p) + (1-w)*logit(ce)); others keep p."""
    b = 1 / (1 + (-(w * lg("p") + (1 - w) * lg(ce))).exp())
    return df.with_columns(pl.when(pl.col(ce).is_null()).then(pl.col("p")).otherwise(b).alias("q"))


def evaluate(pairs, ids, truth, col="q", thrs=None, by=True):
    """His decode (exclusivity + threshold) + macro_f05 over ALL ids. Returns (best row, table of all thr)."""
    from ber.pipeline import decode
    from ber.metric import macro_f05
    thrs = thrs or [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    d = pairs.select("s1", "m", pl.col(col).alias("p"))
    rows = []
    for t in thrs:
        r = macro_f05(decode(d, t, True), truth, ids.select("s1", "country", "bucket") if "bucket" in ids.columns
                      else ids.select("s1", "country"), by="country" if by else None)
        row = {"thr": t, "f05": r["f05"], "sing": r["f05_singletons"], "matched": r["f05_matched"]}
        if by:
            row.update({f"f05_{c}": f for c, f in zip(r["by"]["country"], r["by"]["f"])})
        rows.append(row)
    best = max(rows, key=lambda x: x["f05"])
    return best, rows


def write_json(path, obj):
    """json dump that tolerates numpy / polars scalars."""
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
