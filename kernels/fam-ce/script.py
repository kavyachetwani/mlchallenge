"""fam-ce (GPU): family-consistency STEP 3. Score CE(c, m) for the (c, m) pairs exported by fam-pre with the
ber-ce-base2 checkpoint (e5-base cross-encoder), both orderings averaged in logit space, fp16, max_len MAXLEN,
length-sorted batches, DataParallel over all GPUs.

Val first (val_cm.parquet -> ce_cm_val.parquet), then test (test_cm.parquet -> ce_cm_test.parquet). Test pairs are
ordered by the highest proxy q of the band record they serve (the pairs most likely to change a decision first), with
only pairs of band records with q >= QFLOOR_TEST, and written in chunks so a time cap keeps what was scored.
Writes progress.log, metrics.json.
"""
import glob, json, os, resource, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
MAXLEN, BS = 80, 1024
QFLOOR_TEST = float(os.environ.get("QFLOOR_TEST", "0.02"))
CAP_S = 11.0 * 3600           # stop scoring test before the 12 h session limit
CHUNK = 500_000


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(sub, name):
    """Unique input file `name` under a path containing `sub`."""
    h = sorted(p for p in set(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) if sub in p)
    assert len(h) == 1, (sub, name, h); return h[0]


def load_model(torch):
    """Tokenizer + base2 cross-encoder on GPU (DataParallel over all GPUs), eval mode, fp16 weights."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    d = os.path.dirname(find("ber-ce-base2", "config.json"))
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d, num_labels=1).half().cuda().eval()
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    log("model", d, "GPUs", torch.cuda.device_count())
    return tok, model


def logits(a, b, tok, model, torch):
    """CE logit for every (a, b), batched in text-length order."""
    order = np.argsort(np.array([len(x) + len(y) for x, y in zip(a, b)]), kind="stable")
    out = np.zeros(len(a), np.float32); t = time.time()
    with torch.no_grad():
        for k, i in enumerate(range(0, len(a), BS)):
            idx = order[i:i + BS]
            enc = tok([a[j] for j in idx], [b[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to("cuda")
            out[idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            if k % 200 == 0:
                log(f"  {i + len(idx)}/{len(a)} {(i + len(idx)) / (time.time() - t + 1e-9):.0f} pairs/s")
    return out


def score_both(df, tok, model, torch):
    """Mean logit of both orderings -> probability column ce_cm."""
    a, b = df["a"].to_list(), df["b"].to_list()
    l1 = logits(a, b, tok, model, torch); l2 = logits(b, a, tok, model, torch)
    z = (l1 + l2) / 2
    return df.select("c", "m").with_columns(pl.Series("ce_cm", 1 / (1 + np.exp(-z)), dtype=pl.Float32),
                                            pl.Series("ce_cm_ab", 1 / (1 + np.exp(-l1)), dtype=pl.Float32))


def main():
    """Val then test."""
    import torch
    tok, model = load_model(torch)
    v = pl.read_parquet(find("fam-pre", "val_cm.parquet"))
    t = time.time(); sv = score_both(v, tok, model, torch)
    M["val"] = {"pairs": v.height, "seconds": round(time.time() - t), "pairs_per_s_both": round(v.height / (time.time() - t + 1e-9))}
    sv.write_parquet(f"{W}/ce_cm_val.parquet"); log("val done", M["val"])
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1)
    tb = pl.read_parquet(find("fam-pre", "test_band.parquet"), columns=["s1", "c", "q", "s1c"]).filter(pl.col("q") >= QFLOOR_TEST)
    an = pl.read_parquet(find("fam-pre", "test_anchor.parquet"))
    pri = pl.concat([tb.select("c", "s1", "q").join(an, on="s1").select("c", "m", "q"),
                     tb.filter(pl.col("s1c").is_not_null()).select("c", pl.col("s1c").alias("s1"), "q").join(an, on="s1").select("c", "m", "q")])
    pri = pri.group_by("c", "m").agg(pl.col("q").max())
    tc = pl.read_parquet(find("fam-pre", "test_cm.parquet")).join(pri, on=["c", "m"]).sort("q", descending=True)
    M["test"] = {"qfloor": QFLOOR_TEST, "pairs": tc.height, "scored": 0}
    log("test pairs", tc.height, "q floor", QFLOOR_TEST)
    t = time.time(); parts = []
    for i in range(0, tc.height, CHUNK):
        if time.time() - T0 > CAP_S:
            log("time cap reached at", i); M["test"]["capped_at_q"] = float(tc["q"][i]); break
        parts.append(score_both(tc.slice(i, CHUNK), tok, model, torch))
        pl.concat(parts).write_parquet(f"{W}/ce_cm_test.parquet")
        M["test"]["scored"] = i + parts[-1].height; M["test"]["seconds"] = round(time.time() - t)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1)
        log("test scored", M["test"])
    M["status"] = "done"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    M["runtime_s"] = round(time.time() - T0)
    json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
