"""
ce-train: Fine-tune intfloat/multilingual-e5-small as a cross-encoder for entity resolution.

Reads normalised records + candidate pairs from Jivansh's blocking outputs.
Constructs text pairs "<name> | <address>" for S1 and candidate.
Trains with BCE loss, fp16 autocast, on a single T4/P100 GPU.
Evaluates holdout fold with per-S1 macro F0.5 via f05_decoder.

SMOKE=1 runs a tiny subset (<20 min) and logs throughput for time estimation.
SMOKE=0 runs the full 400K S1 sample, 1 epoch, with wall-clock guard at 4.5h.

License: intfloat/multilingual-e5-small is MIT.
"""

import gc
import json
import os
import pickle
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# 0. INSTALL + IMPORTS
# ---------------------------------------------------------------------------
import subprocess
subprocess.run("pip install -q transformers polars scikit-learn", shell=True)

import polars as pl
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss

# --- Inline f05_decoder (avoid dataset dependency) ---

def _poisson_binomial_pmf(ps):
    """pmf[t] = P(sum of independent Bernoulli(ps) == t)."""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return pmf


def expected_f_topk(p_sorted, beta=0.5):
    """Expected F_beta of predicting top-k (k=1..n) under independence."""
    b2 = beta * beta
    n = len(p_sorted)
    ef = np.zeros(n)
    for k in range(1, n + 1):
        pa = _poisson_binomial_pmf(p_sorted[:k])
        pb = _poisson_binomial_pmf(p_sorted[k:])
        a = np.arange(k + 1)[:, None]
        b = np.arange(n - k + 1)[None, :]
        f = (1 + b2) * a / (b2 * (a + b) + k)
        ef[k - 1] = (pa[:, None] * pb[None, :] * f).sum()
    return ef


def decode(cand_ids, probs, beta=0.5, q0=None, max_k=None):
    """Return (chosen_ids, expected_score) for one S1 entity."""
    if len(cand_ids) == 0:
        return [], 1.0 if q0 is None else q0
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    order = np.argsort(-probs)
    p = probs[order]
    ef = expected_f_topk(p, beta)
    p_empty_ind = float(np.prod(1 - p))
    if q0 is None:
        q0 = p_empty_ind
    else:
        ef = ef * (1 - q0) / max(1 - p_empty_ind, 1e-12)
    if max_k is not None:
        ef = ef[:max_k]
    k_best = int(np.argmax(ef)) + 1
    if ef[k_best - 1] <= q0:
        return [], q0
    return [cand_ids[i] for i in order[:k_best]], float(ef[k_best - 1])


def f_beta(truth, pred, beta=0.5):
    """Exact per-entity F-beta metric as specified by the organisers."""
    truth, pred = set(truth), set(pred)
    if not truth and not pred:
        return 1.0
    if not truth or not pred:
        return 0.0
    tp = len(truth & pred)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(pred), tp / len(truth)
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)

WORK = "/kaggle/working"
os.makedirs(f"{WORK}/ce_model", exist_ok=True)
os.makedirs(f"{WORK}/output", exist_ok=True)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
SMOKE = int(os.environ.get("SMOKE", "0"))  # 1 = smoke test, 0 = full run
MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_LEN = 128         # p99 ~109 tokens from probe; round up to 128
TOP_K = 10            # candidates per S1 (adjusted after probe)
HOLDOUT_FOLD = 0      # which fold to hold out
N_FOLDS = 5
MAX_S1 = 400_000      # same as kb-train-v2
BATCH_SIZE = 256      # will be reduced if OOM
LR = 5e-5
WARMUP_FRAC = 0.05
GRAD_CLIP = 1.0
WALL_CLOCK_LIMIT = 4.5 * 3600  # 4.5 hours
CHECKPOINT_INTERVAL = 30 * 60  # 30 minutes

if SMOKE:
    SMOKE_S1_TRAIN = 3000
    SMOKE_S1_VAL = 1000

START_TIME = time.time()


def log(*a):
    """Timestamped logger for progress tracking."""
    elapsed = time.time() - START_TIME
    print(f"[{elapsed/60:.1f}m]", *a, flush=True)


def time_left():
    """Seconds remaining before wall-clock guard."""
    return WALL_CLOCK_LIMIT - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# 1. LOCATE FILES
# ---------------------------------------------------------------------------
log("=== LOCATING INPUT FILES ===")

INPUT = "/kaggle/input"


def find_file(name):
    """Recursively find a file under /kaggle/input."""
    for root, dirs, files in os.walk(INPUT):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found under {INPUT}")


TRAIN_S1N = find_file("train_s1n.parquet")
TRAIN_S23N = find_file("train_s23n.parquet")
TRAIN_CAND = find_file("train_cand.parquet")
TRAIN_DENSE = find_file("train_dense.parquet")
GT_PATH = find_file("train_ground_truth.tsv")
log("All files located.")


# ---------------------------------------------------------------------------
# 2. LOAD GROUND TRUTH
# ---------------------------------------------------------------------------
log("=== LOADING GROUND TRUTH ===")

gt = pl.read_csv(GT_PATH, separator="\t", quote_char=None,
                 schema_overrides={"source1_entity_id": pl.Utf8,
                                   "matched_entity_ids": pl.Utf8})
gt_edges = (gt.select(
    pl.col("source1_entity_id").alias("s1"),
    pl.col("matched_entity_ids").str.split(",").alias("m"))
    .explode("m")
    .filter(pl.col("m").is_not_null() & (pl.col("m") != "")))
log(f"Ground truth edges: {len(gt_edges):,}")

# Build lookup: s1 -> set(matches)
gt_dict = {}
for row in gt_edges.iter_rows():
    gt_dict.setdefault(row[0], set()).add(row[1])


# ---------------------------------------------------------------------------
# 3. LOAD NORMALISED RECORDS + BUILD TEXT ARRAYS
# ---------------------------------------------------------------------------
log("=== LOADING NORMALISED RECORDS ===")

s1n = pl.read_parquet(TRAIN_S1N)
s23n = pl.read_parquet(TRAIN_S23N)
log(f"S1: {len(s1n):,} records, S23: {len(s23n):,} records")

s1_ids = s1n["entity_id"].to_list()
s23_ids = s23n["entity_id"].to_list()


def build_text(df):
    """Build '<name> | <address>' text from raw columns (least-processed).
    Uses business_name/business_address with only NFKD whitespace cleaning."""
    import unicodedata, re
    name_col = "business_name" if "business_name" in df.columns else "name_clean"
    addr_col = "business_address" if "business_address" in df.columns else "addr_clean"
    names = df[name_col].fill_null("").to_list()
    addrs = df[addr_col].fill_null("").to_list() if addr_col in df.columns else [""] * len(df)
    def clean(s):
        """NFKD normalize + collapse whitespace."""
        s = unicodedata.normalize("NFKD", s)
        return re.sub(r'\s+', ' ', s).strip()
    return [f"{clean(n)} | {clean(a)}".strip(" |") for n, a in zip(names, addrs)]


s1_texts = build_text(s1n)
s23_texts = build_text(s23n)
s1_countries = s1n["country"].to_list() if "country" in s1n.columns else [""] * len(s1n)
log(f"Built text arrays: S1[0] = '{s1_texts[0][:80]}...'")
log(f"                   S23[0] = '{s23_texts[0][:80]}...'")

del s1n, s23n
gc.collect()


# ---------------------------------------------------------------------------
# 4. LOAD CANDIDATES, UNION, PRUNE TO TOP-K
# ---------------------------------------------------------------------------
log("=== LOADING CANDIDATES ===")

cand_tok = pl.read_parquet(TRAIN_CAND)
cand_dense = pl.read_parquet(TRAIN_DENSE)

# Union via full outer join on (qi, ci)
cand = cand_tok.join(cand_dense, on=["qi", "ci"], how="full", coalesce=True)
del cand_tok, cand_dense
gc.collect()
log(f"Union candidates: {len(cand):,}")

# Fill nulls in rank columns
rank_cols = [c for c in cand.columns if c.endswith("_rank")]
score_cols = [c for c in cand.columns if c.endswith("_score")]
for c in rank_cols:
    cand = cand.with_columns(pl.col(c).cast(pl.Float32).fill_null(999.0))
for c in score_cols:
    cand = cand.with_columns(pl.col(c).cast(pl.Float32).fill_null(0.0))

# Compute best rank across all routes
if rank_cols:
    cand = cand.with_columns(
        pl.min_horizontal(*[pl.col(c) for c in rank_cols]).alias("best_rank"))
else:
    cand = cand.with_columns(
        pl.max_horizontal(*[pl.col(c) for c in score_cols]).alias("_bs"))
    cand = cand.with_columns(
        pl.col("_bs").rank("ordinal", descending=True).over("qi").alias("best_rank"))

# Prune to top-K per S1
log(f"Pruning to top-{TOP_K} candidates per S1...")
cand = cand.with_columns(
    pl.col("best_rank").rank("ordinal", descending=False).over("qi")
    .cast(pl.UInt32).alias("_rk"))
cand = cand.filter(pl.col("_rk") <= TOP_K).drop("_rk")
log(f"After pruning: {len(cand):,} pairs, {cand['qi'].n_unique():,} S1")

# Add entity IDs and labels
qi_arr = cand["qi"].to_numpy()
ci_arr = cand["ci"].to_numpy()
cand = cand.with_columns(
    pl.Series("s1", [s1_ids[i] for i in qi_arr]),
    pl.Series("cand_id", [s23_ids[i] for i in ci_arr]),
    pl.Series("country", [s1_countries[i] for i in qi_arr]),
)

# Label from ground truth
labels = []
for row in cand.iter_rows(named=True):
    s1 = row["s1"]
    cid = row["cand_id"]
    labels.append(1 if s1 in gt_dict and cid in gt_dict[s1] else 0)
cand = cand.with_columns(pl.Series("label", labels, dtype=pl.Int8))

log(f"Positives: {sum(labels):,}, Negatives: {len(labels) - sum(labels):,}")


# ---------------------------------------------------------------------------
# 5. SUBSAMPLE S1 + FOLD ASSIGNMENT (matching kb-train-v2 exactly)
# ---------------------------------------------------------------------------
log("=== SUBSAMPLING + FOLD ASSIGNMENT ===")

# Hash-based subsample (same logic as kb-train-v2)
s1_meta = pl.DataFrame({
    "entity_id": s1_ids,
    "country": s1_countries,
})
n_total = len(s1_meta)

if n_total > MAX_S1:
    frac = MAX_S1 / n_total
    keep_h = (s1_meta.select(
        (pl.col("entity_id").hash(42) % 10000).alias("h"))["h"].to_numpy()
        < int(frac * 10000))
    keep_set = set(np.array(s1_ids)[keep_h])
    log(f"Hash subsample: {sum(keep_h):,} / {n_total:,} S1")
else:
    keep_set = set(s1_ids)

# Filter candidates to subsampled S1
cand = cand.filter(pl.col("s1").is_in(list(keep_set)))
log(f"After subsample filter: {len(cand):,} pairs, {cand['s1'].n_unique():,} S1")

# GroupKFold assignment
unique_s1 = sorted(cand["s1"].unique().to_list())
gkf = GroupKFold(n_splits=N_FOLDS)
s1_to_fold = {}
dummy = np.zeros((len(unique_s1), 1))
for fold_i, (_, val_idx) in enumerate(gkf.split(dummy, dummy, unique_s1)):
    for idx in val_idx:
        s1_to_fold[unique_s1[idx]] = fold_i

cand = cand.with_columns(
    pl.col("s1").replace_strict(s1_to_fold, default=-1).alias("fold"))

fold_counts = cand.group_by("fold").agg(
    pl.col("s1").n_unique().alias("n_s1"),
    pl.len().alias("n_pairs"))
log(f"Fold assignment:\n{fold_counts}")


# ---------------------------------------------------------------------------
# 6. SMOKE TEST SUBSAMPLE
# ---------------------------------------------------------------------------
if SMOKE:
    log("=== SMOKE TEST: subsampling further ===")
    # Take a small number of S1 for train + val
    train_s1_all = cand.filter(pl.col("fold") != HOLDOUT_FOLD)["s1"].unique().to_list()
    val_s1_all = cand.filter(pl.col("fold") == HOLDOUT_FOLD)["s1"].unique().to_list()

    rng = np.random.default_rng(42)
    train_s1_smoke = set(rng.choice(train_s1_all, size=min(SMOKE_S1_TRAIN, len(train_s1_all)), replace=False))
    val_s1_smoke = set(rng.choice(val_s1_all, size=min(SMOKE_S1_VAL, len(val_s1_all)), replace=False))

    cand = cand.filter(
        pl.col("s1").is_in(list(train_s1_smoke) + list(val_s1_smoke)))
    log(f"Smoke subset: {cand['s1'].n_unique():,} S1, {len(cand):,} pairs")


# ---------------------------------------------------------------------------
# 7. BUILD PAIR DATASET
# ---------------------------------------------------------------------------
log("=== BUILDING PAIR DATASET ===")


class PairDataset(Dataset):
    """Dataset of (text_a, text_b, label) pairs for cross-encoder training."""

    def __init__(self, text_a, text_b, labels, tokenizer, max_len):
        self.text_a = text_a
        self.text_b = text_b
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.text_a[idx], self.text_b[idx],
            max_length=self.max_len, truncation=True,
            padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
log(f"Tokenizer loaded: {MODEL_NAME}")

# Measure token lengths on a sample to validate MAX_LEN
sample_qi = cand["qi"].to_numpy()[:2000]
sample_ci = cand["ci"].to_numpy()[:2000]
sample_enc = tokenizer(
    [s1_texts[i] for i in sample_qi],
    [s23_texts[i] for i in sample_ci],
    truncation=False, padding=False)
token_lens = [len(ids) for ids in sample_enc["input_ids"]]
p50 = int(np.percentile(token_lens, 50))
p90 = int(np.percentile(token_lens, 90))
p99 = int(np.percentile(token_lens, 99))
log(f"Token lengths: p50={p50}, p90={p90}, p99={p99}")

# Adjust MAX_LEN if needed
if p99 < MAX_LEN - 10:
    MAX_LEN = max(64, ((p99 + 15) // 16) * 16)  # round up to multiple of 16
    log(f"Adjusted MAX_LEN to {MAX_LEN}")

# Split into train/val
train_mask = cand["fold"].to_numpy() != HOLDOUT_FOLD
val_mask = ~train_mask

train_qi = cand["qi"].to_numpy()[train_mask]
train_ci = cand["ci"].to_numpy()[train_mask]
train_labels = cand["label"].to_numpy()[train_mask]
val_qi = cand["qi"].to_numpy()[val_mask]
val_ci = cand["ci"].to_numpy()[val_mask]
val_labels = cand["label"].to_numpy()[val_mask]
val_s1 = cand["s1"].to_numpy()[val_mask]
val_cand_ids = cand["cand_id"].to_numpy()[val_mask]

log(f"Train: {len(train_labels):,} pairs ({train_labels.sum():,} pos)")
log(f"Val:   {len(val_labels):,} pairs ({val_labels.sum():,} pos)")

train_ds = PairDataset(
    [s1_texts[i] for i in train_qi],
    [s23_texts[i] for i in train_ci],
    train_labels.tolist(), tokenizer, MAX_LEN)
val_ds = PairDataset(
    [s1_texts[i] for i in val_qi],
    [s23_texts[i] for i in val_ci],
    val_labels.tolist(), tokenizer, MAX_LEN)

# Free text arrays after building datasets — they're copied into the Dataset
del s1_texts, s23_texts, s1_countries, s1_ids, s23_ids
gc.collect()

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
                        num_workers=2, pin_memory=True)


# ---------------------------------------------------------------------------
# 8. MODEL + TRAINING
# ---------------------------------------------------------------------------
log("=== TRAINING ===")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Device: {device}")
if torch.cuda.is_available():
    log(f"GPU: {torch.cuda.get_device_name()}")
    log(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=1)
model = model.to(device)
log(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader)
warmup_steps = int(total_steps * WARMUP_FRAC)

# Linear warmup + linear decay schedule
def lr_schedule(step):
    """Linear warmup then linear decay to 0."""
    if step < warmup_steps:
        return step / max(warmup_steps, 1)
    return max(0.0, 1.0 - (step - warmup_steps) / max(total_steps - warmup_steps, 1))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
scaler = GradScaler()
loss_fn = nn.BCEWithLogitsLoss()

log(f"Total steps: {total_steps}, warmup: {warmup_steps}")
log(f"Batch size: {BATCH_SIZE}, MAX_LEN: {MAX_LEN}")

# Training loop
model.train()
last_checkpoint = time.time()
train_losses = []
step_times = []

for step, batch in enumerate(train_loader):
    # Wall-clock guard
    if time_left() < 300:
        log("WALL-CLOCK GUARD: stopping training early!")
        break

    step_start = time.time()

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    optimizer.zero_grad()

    with autocast(dtype=torch.float16):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.squeeze(-1)
        loss = loss_fn(logits, labels)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    train_losses.append(loss.item())
    step_times.append(time.time() - step_start)

    if step % 100 == 0:
        avg_loss = np.mean(train_losses[-100:])
        avg_step_time = np.mean(step_times[-100:])
        pairs_per_sec = BATCH_SIZE / avg_step_time
        log(f"Step {step}/{total_steps}: loss={avg_loss:.4f}, "
            f"lr={scheduler.get_last_lr()[0]:.2e}, "
            f"{pairs_per_sec:.0f} pairs/sec, "
            f"ETA={avg_step_time * (total_steps - step) / 60:.0f}m")

    # Periodic checkpoint
    if time.time() - last_checkpoint > CHECKPOINT_INTERVAL:
        log("Saving periodic checkpoint...")
        model.save_pretrained(f"{WORK}/ce_model", safe_serialization=True)
        tokenizer.save_pretrained(f"{WORK}/ce_model")
        last_checkpoint = time.time()
        log("Checkpoint saved.")

# Final save
log("Saving final model...")
model.save_pretrained(f"{WORK}/ce_model", safe_serialization=True)
tokenizer.save_pretrained(f"{WORK}/ce_model")

# Training throughput summary
avg_step_time = np.mean(step_times) if step_times else 0
train_pairs_per_sec = BATCH_SIZE / avg_step_time if avg_step_time > 0 else 0
log(f"Training done: {len(step_times)} steps, {train_pairs_per_sec:.0f} pairs/sec avg")


# ---------------------------------------------------------------------------
# 9. INFERENCE ON HOLDOUT
# ---------------------------------------------------------------------------
log("=== HOLDOUT INFERENCE ===")

model.eval()
all_probs = []
infer_times = []

with torch.no_grad():
    for batch in val_loader:
        t0 = time.time()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with autocast(dtype=torch.float16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(-1)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        infer_times.append(time.time() - t0)

all_probs = np.concatenate(all_probs)
infer_pairs_per_sec = len(val_labels) / sum(infer_times) if infer_times else 0
log(f"Inference: {len(all_probs):,} pairs, {infer_pairs_per_sec:.0f} pairs/sec")


# ---------------------------------------------------------------------------
# 10. EVALUATION: AUC, LOGLOSS, F0.5
# ---------------------------------------------------------------------------
log("=== EVALUATION ===")

# Pair-level metrics
auc = roc_auc_score(val_labels, all_probs)
ll = log_loss(val_labels, np.clip(all_probs, 1e-7, 1 - 1e-7))
log(f"Pair AUC: {auc:.4f}, LogLoss: {ll:.4f}")

# Per-S1 macro F0.5 using f05_decoder
holdout_df = pl.DataFrame({
    "s1": val_s1,
    "cand_id": val_cand_ids,
    "ce_prob": all_probs.astype(np.float32),
    "label": val_labels.astype(np.int8),
})
holdout_df.write_parquet(f"{WORK}/ce_holdout.parquet")

# Group by S1 and decode
f05_scores = []
unique_val_s1 = set(val_s1)
for s1_id in unique_val_s1:
    mask = holdout_df.filter(pl.col("s1") == s1_id)
    cands = mask["cand_id"].to_list()
    probs = mask["ce_prob"].to_list()
    chosen, _ = decode(cands, probs, beta=0.5)
    truth = gt_dict.get(s1_id, set())
    f05_scores.append(f_beta(truth, set(chosen), beta=0.5))

macro_f05 = float(np.mean(f05_scores))
log(f"Holdout macro F0.5 (CE-only, f05_decoder): {macro_f05:.4f}")

# Recall@K on holdout
for k in [1, 3, 5, TOP_K]:
    topk_hits = 0
    topk_total = 0
    for s1_id in unique_val_s1:
        truth = gt_dict.get(s1_id, set())
        if not truth:
            continue
        mask = holdout_df.filter(pl.col("s1") == s1_id).sort("ce_prob", descending=True)
        topk_cands = set(mask["cand_id"][:k].to_list())
        topk_hits += len(truth & topk_cands)
        topk_total += len(truth)
    rec = topk_hits / topk_total if topk_total > 0 else 0
    log(f"Holdout Recall@{k}: {rec:.4f}")


# ---------------------------------------------------------------------------
# 11. TIME ESTIMATES FOR FULL RUN
# ---------------------------------------------------------------------------
log("=== TIME ESTIMATES ===")

if SMOKE:
    # Estimate full-run time
    n_train_full = cand.filter(pl.col("fold") != HOLDOUT_FOLD).height
    # Scale back to full subsample (not smoke)
    full_train_s1 = len(keep_set) - fold_counts.filter(
        pl.col("fold") == HOLDOUT_FOLD)["n_s1"][0]
    # Rough: pairs proportional to S1 count
    ratio_train = full_train_s1 / max(len(train_labels), 1)
    est_train_sec = (sum(step_times) * ratio_train)
    est_train_min = est_train_sec / 60

    full_val_pairs = fold_counts.filter(
        pl.col("fold") == HOLDOUT_FOLD)["n_pairs"][0]
    est_infer_sec = full_val_pairs / max(infer_pairs_per_sec, 1)
    est_infer_min = est_infer_sec / 60

    log(f"Estimated full training time: {est_train_min:.0f} min ({est_train_sec/3600:.1f}h)")
    log(f"Estimated full holdout inference: {est_infer_min:.0f} min")
    log(f"Total estimated: {(est_train_sec + est_infer_sec)/60:.0f} min")

    # Test inference estimate
    # Need to compute test candidate count too
    try:
        test_cand_path = find_file("test_cand.parquet")
        test_dense_path = find_file("test_dense.parquet")
        tc = pl.read_parquet(test_cand_path, columns=["qi", "ci"])
        td = pl.read_parquet(test_dense_path, columns=["qi", "ci"])
        tu = pl.concat([tc, td]).unique()
        # Apply same TOP_K pruning estimate
        test_s1_count = tu["qi"].n_unique()
        est_test_pairs = test_s1_count * TOP_K
        est_test_sec = est_test_pairs / max(infer_pairs_per_sec, 1)
        log(f"Estimated test inference: {est_test_pairs:,} pairs, {est_test_sec/3600:.1f}h")
        del tc, td, tu
    except Exception as e:
        log(f"Could not estimate test inference: {e}")


# ---------------------------------------------------------------------------
# 12. SAVE METRICS
# ---------------------------------------------------------------------------
log("=== SAVING METRICS ===")

metrics = {
    "smoke": bool(SMOKE),
    "model": MODEL_NAME,
    "license": "MIT",
    "max_len": MAX_LEN,
    "top_k": TOP_K,
    "batch_size": BATCH_SIZE,
    "holdout_fold": HOLDOUT_FOLD,
    "n_train_pairs": int(len(train_labels)),
    "n_val_pairs": int(len(val_labels)),
    "train_positives": int(train_labels.sum()),
    "val_positives": int(val_labels.sum()),
    "pair_auc": float(auc),
    "pair_logloss": float(ll),
    "holdout_macro_f05": float(macro_f05),
    "train_pairs_per_sec": float(train_pairs_per_sec),
    "infer_pairs_per_sec": float(infer_pairs_per_sec),
    "n_train_steps": len(step_times),
    "avg_train_loss": float(np.mean(train_losses)) if train_losses else 0,
    "token_len_p50": p50,
    "token_len_p90": p90,
    "token_len_p99": p99,
}

if SMOKE:
    metrics["est_full_train_min"] = float(est_train_min) if 'est_train_min' in dir() else -1
    metrics["est_full_infer_min"] = float(est_infer_min) if 'est_infer_min' in dir() else -1

with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

log(f"\n=== {'SMOKE TEST' if SMOKE else 'FULL TRAINING'} COMPLETE ===")
log(f"AUC={auc:.4f}, LogLoss={ll:.4f}, F0.5={macro_f05:.4f}")

# List output files
for root, dirs, files in os.walk(WORK):
    for fname in sorted(files):
        fp = os.path.join(root, fname)
        sz = os.path.getsize(fp) / 1e6
        log(f"  {os.path.relpath(fp, WORK)}  ({sz:.1f} MB)")
