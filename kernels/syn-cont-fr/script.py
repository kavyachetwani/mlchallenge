"""syn-cont-fr (STEP 4, GPU): continue jvmusic/ber-ce-base2 (e5-base cross-encoder, MIT) on real US/India pairs +
synthetic pairs (the stand-in recipe that passed), then score France test pairs.

Training set (one pass, lr 2e-5, bs 128, 200 warm-up steps, linear decay, fp16, both T4s via DataParallel):
  70% real US/India pairs from jvmusic/ber-ce-data + ber-ce-data2 train.parquet (validation-split S1 dropped;
      base2 has seen these pairs: they anchor US/India while the synthetic part teaches France)
  30% synthetic (syn-gen-fr): 75% France, 12.5% US, 12.5% India; synthetic decoys that the starting CE scores > 0.3
      are seen twice (hard negatives).
Scoring:
  ce_val_frsyn.parquet     base2's US/India validation band (74,473 pairs; y for the safety check only)
  ce_fr_syn_test.parquet   (s1, m, ce_prob) for every France pair in syn-gen-fr/fr_score_pairs.parquet
                           (dec-test3 France band [0.003, 0.9995) + P_HN_A suffix pairs + changed-number pairs)
  ce_fr_old.parquet        (s1, m, ce_old) the same pairs scored by the old French CE (jvmusic/ber-ce-fr-train), for
                           the sanity comparison
No France label exists; country is never an input.
"""
import glob, json, os, resource, time, traceback

import numpy as np
import polars as pl

W = "/kaggle/working"
T0 = time.time()
LOGF = open(f"{W}/progress.log", "w")
M = {"status": "started"}
LR, BS, MAXLEN, WARM, CAP_MIN = 2e-5, 128, 128, 200, 60
N_TOTAL, SYN_FRAC, HARD_THR = 950_000, 0.30, 0.3
GEN_SHARE = {"France": 0.75, "US": 0.125, "India": 0.125}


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


def load_model(torch, kernel):
    """Tokenizer + cross-encoder from a kernel's work/ce_model, on GPU (DataParallel over all GPUs)."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    d = os.path.dirname(find(f"{kernel}/work/ce_model/config.json"))
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d, num_labels=1).cuda()
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    log("model", kernel, d, "GPUs", torch.cuda.device_count())
    return tok, model


def score(a, b, tok, model, torch, bs=1024):
    """CE probability for every (a, b), batched in text-length order."""
    model.eval()
    order = np.argsort(np.array([len(x) + len(y) for x, y in zip(a, b)]), kind="stable")
    out = np.zeros(len(a), np.float32); t = time.time()
    with torch.no_grad():
        for k, i in enumerate(range(0, len(a), bs)):
            idx = order[i:i + bs]
            enc = tok([a[j] for j in idx], [b[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out[idx] = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
            if k % 200 == 0:
                log(f"  scored {i + len(idx)}/{len(a)} {(i + len(idx)) / (time.time() - t + 1e-9):.0f} pairs/s")
    return out


def train(tr, tok, model, torch):
    """One time-capped pass of his ce_train.py loop at the continue-training learning rate."""
    from transformers import get_linear_schedule_with_warmup
    A, B, Y = tr["a"].to_list(), tr["b"].to_list(), tr["y"].to_numpy().astype(np.float32)
    n_steps = len(A) // BS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, WARM, n_steps)
    scaler = torch.amp.GradScaler("cuda"); lossf = torch.nn.BCEWithLogitsLoss()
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
        if step % 500 == 0:
            log(f"step {step}/{n_steps} loss {run:.4f} {BS * (step + 1) / (time.time() - t):.0f} pairs/s")
        if time.time() - t > CAP_MIN * 60:
            log(f"time cap at step {step}"); break
    M["train_steps"] = step + 1; M["train_pairs_seen"] = BS * (step + 1); M["train_min"] = round((time.time() - t) / 60, 1)


def main():
    """Build the training mix, continue base2, score validation band + France pairs (new and old French CE)."""
    import torch
    log("torch", torch.__version__, torch.cuda.get_device_name(0), "GPUs", torch.cuda.device_count(), "polars", pl.__version__)
    cols = ["a", "b", pl.col("y").cast(pl.Int8)]
    real = pl.concat([pl.read_parquet(find(f"datasets/jvmusic/{ds}/train.parquet"), columns=["s1", "m", "y", "a", "b"])
                      for ds in ("ber-ce-data", "ber-ce-data2")]).unique(["s1", "m"], keep="first")
    vs = real.select("s1").unique().filter(is_val("s1"))
    real = real.join(vs, on="s1", how="anti")
    assert real.select("s1").unique().filter(is_val("s1")).height == 0
    log("real US/India pairs", real.height, "(validation-split S1 dropped:", vs.height, ") pos rate", round(real["y"].mean(), 3))
    syn = pl.read_parquet(find("syn-gen-fr/synthetic_fr.parquet"))
    log("synthetic", syn.group_by("gen", "y").len().sort("gen", "y").to_dicts())
    tok, model = load_model(torch, "ber-ce-base2")
    dec = syn.filter(pl.col("y") == 0)
    dec = dec.with_columns(pl.Series("ce0", score(dec["a"].to_list(), dec["b"].to_list(), tok, model, torch)))
    pos = syn.filter(pl.col("y") == 1).sample(min(60_000, syn.filter(pl.col("y") == 1).height), seed=1)
    pos = pos.with_columns(pl.Series("ce0", score(pos["a"].to_list(), pos["b"].to_list(), tok, model, torch)))
    M["start_ce_syn_decoys"] = dec.group_by("gen").agg(pl.col("ce0").mean().round(4).alias("mean"), (pl.col("ce0") > 0.5).mean().round(4).alias("gt05")).sort("gen").to_dicts()
    M["start_ce_syn_pos"] = pos.group_by("gen").agg(pl.col("ce0").mean().round(4).alias("mean"), (pl.col("ce0") < 0.5).mean().round(4).alias("lt05")).sort("gen").to_dicts()
    M["start_ce_fr_decoys_by_op"] = (dec.filter(pl.col("gen") == "France").group_by("op").agg(pl.len(), pl.col("ce0").mean().round(4))
                                     .sort("len", descending=True).head(15).to_dicts())
    log("starting CE on synthetic decoys", M["start_ce_syn_decoys"], "positives", M["start_ce_syn_pos"])
    log("starting CE on France synthetic decoys by op", M["start_ce_fr_decoys_by_op"])
    hard = dec.filter(pl.col("ce0") > HARD_THR)
    n_syn = int(N_TOTAL * SYN_FRAC); n_real = N_TOTAL - n_syn
    parts = []
    for T, share in GEN_SHARE.items():
        k = int(n_syn * share)
        h = hard.filter(pl.col("gen") == T).select(cols)
        base = syn.filter(pl.col("gen") == T).select(cols)
        h = h.head(min(h.height, k // 3))                      # hard repeats capped at a third of the country's share
        base = base.sample(min(max(k - h.height, 0), base.height), seed=3)
        parts.append(pl.concat([base, h])); log("synthetic", T, base.height, "+ hard repeats", h.height)
    synp = pl.concat(parts)
    tr = pl.concat([real.select(cols).sample(n_real, seed=4), synp]).sample(fraction=1.0, shuffle=True, seed=7)
    M["train_mix"] = {"real": n_real, "synthetic": synp.height, "pos_rate": round(tr["y"].mean(), 4), "hard": hard.group_by("gen").len().to_dicts()}
    log("training pairs", tr.height, M["train_mix"])
    del dec, pos, syn, real
    train(tr, tok, model, torch)
    inner = model.module if hasattr(model, "module") else model
    inner.save_pretrained(f"{W}/work/ce_model"); tok.save_pretrained(f"{W}/work/ce_model")
    # safety check band (US/India validation, labels used only for evaluation downstream)
    vb = pl.read_parquet(find("syn-gen-fr/val_band_text.parquet"))
    vb = vb.with_columns(pl.Series("ce_new", score(vb["a"].to_list(), vb["b"].to_list(), tok, model, torch)))
    vb.select("s1", "m", "y", "p", pl.col("ce").alias("ce_base2"), "ce_new").write_parquet(f"{W}/ce_val_frsyn.parquet")
    from sklearn.metrics import roc_auc_score
    M["val_band_auc"] = {"p": round(roc_auc_score(vb["y"], vb["p"]), 4), "base2": round(roc_auc_score(vb["y"], vb["ce"]), 4),
                         "new": round(roc_auc_score(vb["y"], vb["ce_new"]), 4)}
    log("US/India val band AUC", M["val_band_auc"])
    # France pairs
    fp = pl.read_parquet(find("syn-gen-fr/fr_score_pairs.parquet"))
    fp = fp.with_columns(pl.Series("ce_prob", score(fp["a"].to_list(), fp["b"].to_list(), tok, model, torch)))
    fp.select("s1", "m", "ce_prob").write_parquet(f"{W}/ce_fr_syn_test.parquet")
    fp.drop("a", "b").write_parquet(f"{W}/ce_fr_syn_detail.parquet")
    log("wrote ce_fr_syn_test.parquet", fp.height)
    del model; torch.cuda.empty_cache()
    tok0, old = load_model(torch, "ber-ce-fr-train")
    fp = fp.with_columns(pl.Series("ce_old", score(fp["a"].to_list(), fp["b"].to_list(), tok0, old, torch)))
    fp.select("s1", "m", "ce_old").write_parquet(f"{W}/ce_fr_old.parquet")
    for flag in ("in_band", "suffix_added", "hn_dropped", "hn_changed"):
        g = fp.filter(pl.col(flag))
        M[f"mean_{flag}"] = {"n": g.height, "new": round(float(g["ce_prob"].mean()), 4), "old": round(float(g["ce_old"].mean()), 4),
                             "new_gt05": round(float((g["ce_prob"] > 0.5).mean()), 4), "old_gt05": round(float((g["ce_old"] > 0.5).mean()), 4)}
        log(flag, M[f"mean_{flag}"])
    M["status"] = "ok"


if __name__ == "__main__":
    try:
        main()
    except Exception:
        M["status"] = "error"; M["error"] = traceback.format_exc(); log(M["error"])
    finally:
        M["runtime_s"] = round(time.time() - T0)
        json.dump(M, open(f"{W}/metrics.json", "w"), indent=1, default=str); log("DONE", M["status"])
