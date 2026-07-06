"""syn-ceus: honest US-only cross-encoder for the unseen-country stand-in (plan B for jvmusic/ber-ceus-train, private).

1. Training pairs = the US S1 rows of jvmusic/ber-ce-data + ber-ce-data2 train.parquet (s1, m, y, a, b); no India
   S1, no validation-split S1 (asserted). Country selects rows only; it is never a feature.
2. intfloat/multilingual-e5-small (MIT) fine-tuned as a cross-encoder exactly like his scripts/ce_train.py
   (lr 5e-5, bs 128, maxlen 128, 500 warm-up steps, linear decay, fp16, 55-minute cap).
3. Scores EVERY blocked candidate pair (tok rank <= 20 U dense rank <= 20 U reverse dense rank <= 2) of the
   validation S1 (his split: hash(11)%1000 in [450,900) and hash(13)%10 == 0). This is a superset of any stage-2
   band, so the stand-in's band (from syn-usonly, running in parallel) is a join, not a second GPU pass.
Outputs: work/ce_model/, ce_valcands.parquet (s1, m, ce), progress.log, metrics.json (always written).
Text of a record = "business_name | business_address" from the raw TSVs (same as ce_data.py).
"""
import glob, json, os, resource, sys, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
LR, BS, MAXLEN, CAP_MIN, WARM = 5e-5, 128, 128, 55, 500
BASE = "intfloat/multilingual-e5-small"


def log(*a):
    """Timestamped line with peak RSS, to stdout and progress.log."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOGF.write(line + "\n"); LOGF.flush()


def find(pattern):
    """Unique path under /kaggle/input for a recursive glob."""
    hits = sorted(set(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)))
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def read_tsv(path, cols):
    """Raw competition TSV, all strings."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=cols)


def is_val(c):
    """His validation split on an S1 id column (dec recipe, frac_a = frac_b = 0.45)."""
    return (pl.col(c).hash(11) % 1000).is_between(450, 899) & ((pl.col(c).hash(13) % 10) == 0)


def training_pairs(trc):
    """US rows of ber-ce-data + ber-ce-data2 train pairs, deduplicated, shuffled."""
    parts = []
    for ds in ["ber-ce-data", "ber-ce-data2"]:
        d = pl.read_parquet(find(f"datasets/jvmusic/{ds}/train.parquet"), columns=["s1", "m", "y", "a", "b"])
        n0 = d.height
        d = d.join(trc, on="s1", how="left")
        assert d["country"].null_count() == 0
        d = d.filter(pl.col("country") == "US").drop("country")
        log(ds, "pairs", n0, "-> US", d.height, "S1", d["s1"].n_unique(), "pos rate", round(d["y"].mean(), 3))
        parts.append(d)
    tr = pl.concat(parts)
    n0 = tr.height
    tr = tr.unique(["s1", "m"], keep="first")
    log("union", n0, "-> unique (s1, m)", tr.height)
    vs = tr.select("s1").unique().filter(is_val("s1"))
    n0 = tr.height
    tr = tr.join(vs, on="s1", how="anti")                 # never train on a validation-split S1
    log("dropped validation-split S1", vs.height, "pairs", n0 - tr.height, "-> training pairs", tr.height)
    M["dropped_val_s1"] = vs.height
    assert tr.select("s1").unique().filter(is_val("s1")).height == 0, "validation S1 in CE training"
    M["train_pairs"] = tr.height; M["train_s1"] = tr["s1"].n_unique(); M["train_pos_rate"] = round(tr["y"].mean(), 4)
    return tr.sample(fraction=1.0, shuffle=True, seed=2)


def train(tr, tok, model, torch):
    """His ce_train.py loop: AdamW, linear warm-up/decay over one epoch, fp16 autocast, time cap."""
    from transformers import get_linear_schedule_with_warmup
    A, B, Y = tr["a"].to_list(), tr["b"].to_list(), tr["y"].to_numpy().astype(np.float32)
    n_steps = len(A) // BS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, WARM, n_steps)
    scaler = torch.cuda.amp.GradScaler(); lossf = torch.nn.BCEWithLogitsLoss()
    model.train(); t = time.time(); run = 0.0; step = 0
    for step in range(n_steps):
        i = step * BS
        enc = tok(A[i:i + BS], B[i:i + BS], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logit = model(**enc).logits.squeeze(-1)
        loss = lossf(logit.float(), torch.from_numpy(Y[i:i + BS]).cuda())
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        run = 0.98 * run + 0.02 * loss.item()
        if step % 1000 == 0:
            log(f"step {step}/{n_steps} loss {run:.4f} {BS * (step + 1) / (time.time() - t):.0f} pairs/s")
        if time.time() - t > CAP_MIN * 60:
            log(f"time cap at step {step} ({BS * step} pairs)"); break
    M["train_steps"] = step + 1; M["train_pairs_seen"] = BS * (step + 1); M["train_min"] = round((time.time() - t) / 60, 1)
    model.save_pretrained(f"{W}/work/ce_model"); tok.save_pretrained(f"{W}/work/ce_model")
    log("model saved", M["train_pairs_seen"], "pairs seen")


def val_candidates():
    """(s1, m, a, b) for every blocked candidate of the validation S1 (tok20 U dense20 U rdense2)."""
    s1n = pl.read_parquet(find("ber-block-train/work/train_s1n.parquet"), columns=["entity_id"])["entity_id"]
    s23n = pl.read_parquet(find("ber-block-train/work/train_s23n.parquet"), columns=["entity_id"])["entity_id"]
    vq = pl.DataFrame({"s1": s1n}).with_row_index("qi").filter(is_val("s1"))
    log("validation S1", vq.height)
    keep = vq["qi"].cast(pl.Int64).implode()
    routes = []
    for path, rk, cap in [("ber-block-train/work/train_cand.parquet", "tok_rank", 20),
                          ("ber-dense2/work/train_dense.parquet", "dense_rank", 20),
                          ("ber-dense2/work/train_dense_rev.parquet", "rdense_rank", 2)]:
        r = (pl.scan_parquet(find(path)).filter(pl.col("qi").cast(pl.Int64).is_in(keep) & (pl.col(rk) <= cap))
             .select(pl.col("qi").cast(pl.Int64), pl.col("ci").cast(pl.Int64)).collect())
        log(path, "pairs", r.height)
        routes.append(r)
    pr = pl.concat(routes).unique()
    pr = pr.with_columns(s1n.gather(pr["qi"]).alias("s1"), s23n.gather(pr["ci"]).alias("m")).select("s1", "m")
    log("union candidate pairs", pr.height, "per S1", round(pr.height / vq.height, 2))
    dd = find("dataset/train/train_source1.tsv").rsplit("/", 1)[0]
    txt = lambda df: df.select("entity_id", (pl.col("business_name") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    s1t = txt(read_tsv(f"{dd}/train_source1.tsv", ["entity_id", "business_name", "business_address"]))
    s23t = pl.concat([txt(read_tsv(f"{dd}/train_source{k}.tsv", ["entity_id", "business_name", "business_address"])) for k in (2, 3)])
    n0 = pr.height
    pr = (pr.join(s1t.rename({"entity_id": "s1", "t": "a"}), on="s1")
            .join(s23t.rename({"entity_id": "m", "t": "b"}), on="m"))
    assert pr.height == n0, f"text join lost {n0 - pr.height} pairs"
    M["val_s1"] = vq.height; M["val_cand_pairs"] = pr.height
    return pr


def score(df, tok, model, torch, bs=1024):
    """CE probability for every pair, batched in text-length order (little padding)."""
    model.eval()
    order = np.argsort((df["a"].str.len_chars() + df["b"].str.len_chars()).to_numpy(), kind="stable")
    A, B = df["a"].to_list(), df["b"].to_list()
    out = np.zeros(len(A), np.float32); t = time.time()
    with torch.no_grad():
        for k, i in enumerate(range(0, len(A), bs)):
            idx = order[i:i + bs]
            enc = tok([A[j] for j in idx], [B[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True,
                      return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out[idx] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
            if k % 500 == 0:
                log(f"scored {i + len(idx)}/{len(A)} {(i + len(idx)) / (time.time() - t):.0f} pairs/s")
    return out


def main():
    """Train the US-only CE, then score the validation candidate superset and report sanity AUCs."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), "polars", pl.__version__)
    os.makedirs(f"{W}/work", exist_ok=True)
    dd = find("dataset/train/train_source1.tsv").rsplit("/", 1)[0]
    trc = read_tsv(f"{dd}/train_source1.tsv", ["entity_id", "country"]).rename({"entity_id": "s1"})
    tr = training_pairs(trc)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).cuda()
    train(tr, tok, model, torch)
    del tr
    vc = val_candidates()
    vc = vc.with_columns(pl.Series("ce", score(vc, tok, model, torch)))
    vc.select("s1", "m", "ce").write_parquet(f"{W}/ce_valcands.parquet")
    log("wrote ce_valcands.parquet", vc.height)
    # sanity only: AUC over all candidates per country (labels are read for EVALUATION, not training)
    from sklearn.metrics import roc_auc_score
    gt = (read_tsv(f"{dd}/train_ground_truth.tsv", ["source1_entity_id", "matched_entity_ids"])
          .select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m"))
          .explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != "")).with_columns(pl.lit(1).alias("y")))
    v = vc.select("s1", "m", "ce").join(gt, on=["s1", "m"], how="left").with_columns(pl.col("y").fill_null(0)).join(trc, on="s1")
    M["cand_auc"] = {c: round(roc_auc_score(g["y"], g["ce"]), 4) for (c,), g in v.group_by("country")}
    log("all-candidate AUC by country", M["cand_auc"])
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str)
        log("DONE", M["status"])
