"""syn-cont (STEP 3, GPU): continue the US-only cross-encoder (syn-ceus) with and without synthetic pairs, then score
the stand-in's validation band (syn-usonly val_scores, 0.02 <= p < 0.998, US + unseen India).

Arms (both start from syn-ceus/work/ce_model, identical hyper-parameters, same number of training pairs):
  SYN   ~70% fresh real US pairs + ~30% synthetic (75% synthetic India, 25% synthetic US), hard synthetic decoys
        (starting CE > 0.3) seen twice
  CTRL  the same number of pairs, all fresh real US pairs (isolates the effect of the synthetic pairs)
Fresh real US pairs = the US pairs of ber-ce-data + ber-ce-data2 (validation-split S1 dropped) that syn-ceus did NOT
reach before its time cap (same dedup + seed-2 shuffle as syn-ceus, rows after train_pairs_seen).
lr 2e-5, bs 128, 200 warm-up steps, linear decay over one pass, fp16, CAP_MIN per arm.
No India label is used for training; India labels (val_scores y) are read only for the final band AUC.
Outputs: ce_val_syn.parquet, ce_val_ctrl.parquet (s1, m, ce), work/ce_model_syn/, progress.log, metrics.json.
"""
import glob, json, os, resource, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
LR, BS, MAXLEN, WARM, CAP_MIN = 2e-5, 128, 128, 200, 35
N_TOTAL, SYN_FRAC, INDIA_FRAC, HARD_THR = 950_000, 0.30, 0.75, 0.3
BAND = (0.02, 0.998)


def log(*a):
    """Timestamped line with peak RSS."""
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s mem {mem:5.1f}GB] " + " ".join(str(x) for x in a)
    print(line, flush=True); LOGF.write(line + "\n"); LOGF.flush()


def find(p):
    """Unique input path for a recursive glob."""
    h = sorted(set(glob.glob(f"/kaggle/input/**/{p}", recursive=True))); assert len(h) == 1, (p, h); return h[0]


def is_val(c):
    """His validation split (dec recipe)."""
    return (pl.col(c).hash(11) % 1000).is_between(450, 899) & ((pl.col(c).hash(13) % 10) == 0)


def read_tsv(path, cols):
    """Raw competition TSV, all strings."""
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False, columns=cols)


def fresh_real(trc):
    """US CE pairs syn-ceus never reached (identical construction and shuffle, rows after train_pairs_seen)."""
    parts = []
    for ds in ["ber-ce-data", "ber-ce-data2"]:
        d = pl.read_parquet(find(f"datasets/jvmusic/{ds}/train.parquet"), columns=["s1", "m", "y", "a", "b"])
        d = d.join(trc, on="s1", how="left").filter(pl.col("country") == "US").drop("country")
        parts.append(d)
    tr = pl.concat(parts).unique(["s1", "m"], keep="first")
    vs = tr.select("s1").unique().filter(is_val("s1"))
    tr = tr.join(vs, on="s1", how="anti").sample(fraction=1.0, shuffle=True, seed=2)
    seen = json.load(open(find("syn-ceus/metrics.json")))["train_pairs_seen"]
    fr = pl.concat([tr.slice(seen), tr.slice(0, seen).reverse()])      # fresh first; re-used pairs only if needed
    assert fr.select("s1").unique().filter(is_val("s1")).height == 0
    log("real US pairs", tr.height, "seen by syn-ceus", seen, "fresh", tr.height - seen, "pos rate", round(fr["y"].mean(), 3))
    M["fresh_real"] = tr.height - seen
    return fr


def load_model(torch):
    """Tokenizer + a fresh copy of the syn-ceus cross-encoder on GPU."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    d = os.path.dirname(find("syn-ceus/work/ce_model/config.json"))
    tok = AutoTokenizer.from_pretrained(d)
    return tok, AutoModelForSequenceClassification.from_pretrained(d, num_labels=1).cuda()


def score(df, tok, model, torch, bs=1024):
    """CE probability for every (a, b), batched in text-length order."""
    model.eval()
    order = np.argsort((df["a"].str.len_chars() + df["b"].str.len_chars()).to_numpy(), kind="stable")
    A, B = df["a"].to_list(), df["b"].to_list()
    out = np.zeros(len(A), np.float32)
    with torch.no_grad():
        for i in range(0, len(A), bs):
            idx = order[i:i + bs]
            enc = tok([A[j] for j in idx], [B[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True,
                      return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out[idx] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
    return out


def train(tr, tok, model, torch, name):
    """One pass (time-capped) of his ce_train.py loop at the continue-training learning rate."""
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
            log(f"{name} step {step}/{n_steps} loss {run:.4f} {BS * (step + 1) / (time.time() - t):.0f} pairs/s")
        if time.time() - t > CAP_MIN * 60:
            log(f"{name} time cap at step {step}"); break
    M[f"{name}_steps"] = step + 1; M[f"{name}_pairs_seen"] = BS * (step + 1); M[f"{name}_min"] = round((time.time() - t) / 60, 1)


def band_pairs(dd, trc):
    """Validation band pairs of the US-only stage 2 with text and country (country for reporting only)."""
    va = pl.read_parquet(find("syn-usonly/work/val_scores.parquet"), columns=["s1", "m", "y", "p"])
    vb = va.filter((pl.col("p") >= BAND[0]) & (pl.col("p") < BAND[1]))
    txt = lambda df: df.select("entity_id", (pl.col("business_name") + " | " + pl.col("business_address").fill_null("")).alias("t"))
    s1t = txt(read_tsv(f"{dd}/train_source1.tsv", ["entity_id", "business_name", "business_address"]))
    s23t = pl.concat([txt(read_tsv(f"{dd}/train_source{k}.tsv", ["entity_id", "business_name", "business_address"])) for k in (2, 3)])
    n0 = vb.height
    vb = vb.join(s1t.rename({"entity_id": "s1", "t": "a"}), on="s1").join(s23t.rename({"entity_id": "m", "t": "b"}), on="m").join(trc, on="s1")
    assert vb.height == n0, f"band text join lost {n0 - vb.height}"
    log("band pairs", vb.height, vb.group_by("country").agg(pl.len(), pl.col("y").mean().round(4)).sort("country").to_dicts())
    return vb


def auc_by_country(vb, col):
    """Band AUC per country of a score column."""
    from sklearn.metrics import roc_auc_score
    return {c: round(roc_auc_score(g["y"], g[col]), 4) for (c,), g in vb.group_by("country")}


def main():
    """Build the two training sets, train both arms, score the band, report AUCs."""
    import torch
    log("torch", torch.__version__, torch.cuda.get_device_name(0), "polars", pl.__version__)
    dd = find("dataset/train/train_source1.tsv").rsplit("/", 1)[0]
    trc = read_tsv(f"{dd}/train_source1.tsv", ["entity_id", "country"]).rename({"entity_id": "s1"})
    real = fresh_real(trc)
    syn = pl.read_parquet(find("syn-gen/synthetic.parquet"))
    log("synthetic pairs", syn.group_by("gen", "y").len().sort("gen", "y").to_dicts())
    assert syn.join(pl.DataFrame({"s1": syn["s1"].unique()}).filter(is_val("s1")), on="s1").height == 0, "validation S1 in synthetic"
    vb = band_pairs(dd, trc)
    tok, model = load_model(torch)
    # hard synthetic decoys under the starting CE
    dec = syn.filter(pl.col("y") == 0)
    dec = dec.with_columns(pl.Series("ce0", score(dec, tok, model, torch)))
    hard = dec.filter(pl.col("ce0") > HARD_THR)
    log("synthetic decoys scored by the starting CE:", dec.height, "hard (>0.3):", hard.height,
        hard.group_by("gen").len().to_dicts(), "mean ce0 India/US",
        dec.group_by("gen").agg(pl.col("ce0").mean().round(4)).to_dicts())
    M["hard_decoys"] = hard.group_by("gen").len().to_dicts()
    M["start_ce_on_syn_decoys"] = dec.group_by("gen").agg(pl.col("ce0").mean().round(4), (pl.col("ce0") > 0.5).mean().round(4).alias("gt05")).to_dicts()
    pos = syn.filter(pl.col("y") == 1)
    pos = pos.with_columns(pl.Series("ce0", score(pos, tok, model, torch)))
    M["start_ce_on_syn_pos"] = pos.group_by("gen").agg(pl.col("ce0").mean().round(4), (pl.col("ce0") < 0.5).mean().round(4).alias("lt05")).to_dicts()
    log("starting CE on synthetic positives", M["start_ce_on_syn_pos"], "on decoys", M["start_ce_on_syn_decoys"])
    # SYN arm training set
    n_syn = int(N_TOTAL * SYN_FRAC); n_real = N_TOTAL - n_syn
    cols = ["a", "b", pl.col("y").cast(pl.Int8)]     # real pairs store y as Int8, synthetic as Int64
    synp = []
    for T, frac in [("India", INDIA_FRAC), ("US", 1 - INDIA_FRAC)]:
        k = int(n_syn * frac)
        h = hard.filter(pl.col("gen") == T).select(cols)
        base = syn.filter(pl.col("gen") == T).select(cols)
        base = base.sample(min(max(k - h.height, 0), base.height), seed=3)
        synp.append(pl.concat([base, h]))
        log("SYN", T, "pairs", base.height, "+ hard repeats", h.height)
    synp = pl.concat(synp)
    rr = real.select(cols)
    assert rr.height >= N_TOTAL, f"not enough fresh real pairs {rr.height}"
    tr_syn = pl.concat([rr.head(n_real), synp]).sample(fraction=1.0, shuffle=True, seed=7)
    tr_ctl = rr.head(tr_syn.height).sample(fraction=1.0, shuffle=True, seed=7)
    log("SYN arm", tr_syn.height, "pos rate", round(tr_syn["y"].mean(), 3), "| CTRL arm", tr_ctl.height, "pos rate", round(tr_ctl["y"].mean(), 3))
    M["syn_arm"] = {"pairs": tr_syn.height, "synthetic": synp.height, "pos_rate": round(tr_syn["y"].mean(), 4)}
    # SYN arm
    train(tr_syn, tok, model, torch, "SYN")
    model.save_pretrained(f"{W}/work/ce_model_syn"); tok.save_pretrained(f"{W}/work/ce_model_syn")
    vb = vb.with_columns(pl.Series("ce_syn", score(vb, tok, model, torch)))
    vb.select("s1", "m", pl.col("ce_syn").alias("ce")).write_parquet(f"{W}/ce_val_syn.parquet")
    M["auc_syn"] = auc_by_country(vb, "ce_syn"); log("band AUC SYN", M["auc_syn"])
    # CTRL arm
    del model; torch.cuda.empty_cache()
    tok, model = load_model(torch)
    train(tr_ctl, tok, model, torch, "CTRL")
    vb = vb.with_columns(pl.Series("ce_ctrl", score(vb, tok, model, torch)))
    vb.select("s1", "m", pl.col("ce_ctrl").alias("ce")).write_parquet(f"{W}/ce_val_ctrl.parquet")
    M["auc_ctrl"] = auc_by_country(vb, "ce_ctrl"); M["auc_model"] = auc_by_country(vb, "p")
    log("band AUC CTRL", M["auc_ctrl"], "| stage-2 p", M["auc_model"])
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
