"""
ce-infer: Score all test candidate pairs with the trained cross-encoder.

Reads the saved model from ce-train and test candidates from Jivansh's outputs.
Processes in chunks of S1 entities, writing each chunk to parquet immediately
for resumability. Final output: ce_test.parquet (s1_id, cand_id, ce_prob).

Wall-clock guard at 10.5h: stops and reports which chunks are missing.
"""

import gc
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# 0. INSTALL + IMPORTS
# ---------------------------------------------------------------------------
import subprocess
subprocess.run("pip install -q transformers polars", shell=True)

import polars as pl
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

WORK = "/kaggle/working"
os.makedirs(f"{WORK}/chunks", exist_ok=True)
os.makedirs(f"{WORK}/output", exist_ok=True)

# Config
TOP_K = 10
MAX_LEN = 128      # must match ce-train
BATCH_SIZE = 512    # larger for inference (no gradients)
CHUNK_S1 = 50_000   # S1 entities per chunk
WALL_CLOCK_LIMIT = 10.5 * 3600  # 10.5 hours

START_TIME = time.time()


def log(*a):
    """Timestamped logger."""
    elapsed = time.time() - START_TIME
    print(f"[{elapsed/60:.1f}m]", *a, flush=True)


def time_left():
    """Seconds remaining before wall-clock guard."""
    return WALL_CLOCK_LIMIT - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# 1. LOCATE FILES
# ---------------------------------------------------------------------------
log("=== LOCATING FILES ===")

INPUT = "/kaggle/input"


def find_file(name):
    """Recursively find a file under /kaggle/input."""
    for root, dirs, files in os.walk(INPUT):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found under {INPUT}")


TEST_S1N = find_file("test_s1n.parquet")
TEST_S23N = find_file("test_s23n.parquet")
TEST_CAND = find_file("test_cand.parquet")
TEST_DENSE = find_file("test_dense.parquet")
log("Test data files located.")

# Find the trained model
MODEL_DIR = None
for root, dirs, files in os.walk(INPUT):
    if "config.json" in files and "ce_model" in root:
        MODEL_DIR = root
        break
    if "model.safetensors" in files and "ce_model" in root:
        MODEL_DIR = root
        break
if MODEL_DIR is None:
    # Try top-level of ce-train output
    for root, dirs, files in os.walk(INPUT):
        if "config.json" in files and "tokenizer.json" in files:
            MODEL_DIR = root
            break
log(f"Model directory: {MODEL_DIR}")


# ---------------------------------------------------------------------------
# 2. LOAD MODEL
# ---------------------------------------------------------------------------
log("=== LOADING MODEL ===")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=1)
model = model.to(device)
model.eval()
log(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")


# ---------------------------------------------------------------------------
# 3. LOAD TEST DATA + BUILD TEXT ARRAYS
# ---------------------------------------------------------------------------
log("=== LOADING TEST DATA ===")

s1n = pl.read_parquet(TEST_S1N)
s23n = pl.read_parquet(TEST_S23N)
log(f"Test S1: {len(s1n):,}, S23: {len(s23n):,}")

s1_ids = s1n["entity_id"].to_list()
s23_ids = s23n["entity_id"].to_list()
s1_countries = s1n["country"].to_list() if "country" in s1n.columns else [""] * len(s1n)

import unicodedata, re
def clean(s):
    """NFKD normalize + collapse whitespace."""
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r'\s+', ' ', s).strip()


def build_text(df):
    """Build '<name> | <address>' text from raw columns."""
    name_col = "business_name" if "business_name" in df.columns else "name_clean"
    addr_col = "business_address" if "business_address" in df.columns else "addr_clean"
    names = df[name_col].fill_null("").to_list()
    addrs = df[addr_col].fill_null("").to_list() if addr_col in df.columns else [""] * len(df)
    return [f"{clean(n)} | {clean(a)}".strip(" |") for n, a in zip(names, addrs)]


s1_texts = build_text(s1n)
s23_texts = build_text(s23n)
log(f"Text arrays built. S1[0]: '{s1_texts[0][:60]}...'")

del s1n, s23n
gc.collect()


# ---------------------------------------------------------------------------
# 4. LOAD + UNION + PRUNE CANDIDATES
# ---------------------------------------------------------------------------
log("=== LOADING CANDIDATES ===")

cand_tok = pl.read_parquet(TEST_CAND)
cand_dense = pl.read_parquet(TEST_DENSE)

cand = cand_tok.join(cand_dense, on=["qi", "ci"], how="full", coalesce=True)
del cand_tok, cand_dense
gc.collect()
log(f"Union: {len(cand):,} pairs")

# Fill nulls
rank_cols = [c for c in cand.columns if c.endswith("_rank")]
score_cols = [c for c in cand.columns if c.endswith("_score")]
for c in rank_cols:
    cand = cand.with_columns(pl.col(c).cast(pl.Float32).fill_null(999.0))
for c in score_cols:
    cand = cand.with_columns(pl.col(c).cast(pl.Float32).fill_null(0.0))

# Best rank
if rank_cols:
    cand = cand.with_columns(
        pl.min_horizontal(*[pl.col(c) for c in rank_cols]).alias("best_rank"))
else:
    cand = cand.with_columns(
        pl.max_horizontal(*[pl.col(c) for c in score_cols]).alias("_bs"))
    cand = cand.with_columns(
        pl.col("_bs").rank("ordinal", descending=True).over("qi").alias("best_rank"))

# Prune to top-K
log(f"Pruning to top-{TOP_K}...")
cand = cand.with_columns(
    pl.col("best_rank").rank("ordinal", descending=False).over("qi")
    .cast(pl.UInt32).alias("_rk"))
cand = cand.filter(pl.col("_rk") <= TOP_K).select("qi", "ci")
log(f"After pruning: {len(cand):,} pairs, {cand['qi'].n_unique():,} S1")

# Sort by qi for chunking
cand = cand.sort("qi")

# Map to entity IDs
qi_arr = cand["qi"].to_numpy()
ci_arr = cand["ci"].to_numpy()


# ---------------------------------------------------------------------------
# 5. CHUNKED INFERENCE
# ---------------------------------------------------------------------------
log("=== CHUNKED INFERENCE ===")


class InferDataset(Dataset):
    """Inference dataset for a batch of pairs."""

    def __init__(self, texts_a, texts_b, tokenizer, max_len):
        self.texts_a = texts_a
        self.texts_b = texts_b
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts_a)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts_a[idx], self.texts_b[idx],
            max_length=self.max_len, truncation=True,
            padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


# Determine chunk boundaries by qi
unique_qi = np.unique(qi_arr)
n_chunks = (len(unique_qi) + CHUNK_S1 - 1) // CHUNK_S1
log(f"Total chunks: {n_chunks} ({CHUNK_S1} S1 each)")

total_scored = 0
country_counts = {}

for chunk_i in range(n_chunks):
    # Wall-clock guard
    if time_left() < 600:
        log(f"WALL-CLOCK GUARD at chunk {chunk_i}/{n_chunks}!")
        break

    chunk_path = f"{WORK}/chunks/chunk_{chunk_i:04d}.parquet"

    # Skip if already done (resumable)
    if os.path.exists(chunk_path):
        log(f"Chunk {chunk_i}: already exists, skipping")
        total_scored += pl.scan_parquet(chunk_path).select(pl.len()).collect().item()
        continue

    # Select qi range for this chunk
    qi_start = unique_qi[chunk_i * CHUNK_S1]
    qi_end = unique_qi[min((chunk_i + 1) * CHUNK_S1, len(unique_qi)) - 1]
    mask = (qi_arr >= qi_start) & (qi_arr <= qi_end)
    chunk_qi = qi_arr[mask]
    chunk_ci = ci_arr[mask]

    chunk_texts_a = [s1_texts[q] for q in chunk_qi]
    chunk_texts_b = [s23_texts[c] for c in chunk_ci]

    # Country logging
    for q in set(chunk_qi.tolist()):
        c = s1_countries[q]
        country_counts[c] = country_counts.get(c, 0) + 1

    # Run inference
    ds = InferDataset(chunk_texts_a, chunk_texts_b, tokenizer, MAX_LEN)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=2, pin_memory=True)

    probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with autocast(dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze(-1)
            probs.append(torch.sigmoid(logits).cpu().numpy())

    probs = np.concatenate(probs)

    # Write chunk
    chunk_df = pl.DataFrame({
        "s1_id": [s1_ids[q] for q in chunk_qi],
        "cand_id": [s23_ids[c] for c in chunk_ci],
        "ce_prob": probs.astype(np.float32),
    })
    chunk_df.write_parquet(chunk_path)
    total_scored += len(chunk_df)

    elapsed = time.time() - START_TIME
    pairs_per_sec = total_scored / elapsed if elapsed > 0 else 0
    log(f"Chunk {chunk_i}/{n_chunks}: {len(chunk_df):,} pairs, "
        f"total {total_scored:,}, {pairs_per_sec:.0f} pairs/sec, "
        f"ETA {(len(qi_arr) - total_scored) / max(pairs_per_sec, 1) / 60:.0f}m")

    del ds, loader, probs, chunk_df, chunk_texts_a, chunk_texts_b
    gc.collect()


# ---------------------------------------------------------------------------
# 6. CONCATENATE CHUNKS -> FINAL OUTPUT
# ---------------------------------------------------------------------------
log("=== CONCATENATING ===")

chunk_files = sorted(f for f in os.listdir(f"{WORK}/chunks") if f.endswith(".parquet"))
log(f"Found {len(chunk_files)} chunk files")

if chunk_files:
    parts = [pl.read_parquet(f"{WORK}/chunks/{f}") for f in chunk_files]
    final = pl.concat(parts)
    final.write_parquet(f"{WORK}/ce_test.parquet")
    log(f"Final: {len(final):,} pairs written to ce_test.parquet")
    del parts, final
    gc.collect()

# Report
missing_chunks = [i for i in range(n_chunks)
                  if not os.path.exists(f"{WORK}/chunks/chunk_{i:04d}.parquet")]
log(f"Missing chunks: {missing_chunks if missing_chunks else 'none'}")
log(f"Country distribution (S1 count): {country_counts}")

metrics = {
    "step": "ce-infer",
    "total_scored": total_scored,
    "n_chunks": n_chunks,
    "chunks_completed": n_chunks - len(missing_chunks),
    "missing_chunks": missing_chunks,
    "country_counts": country_counts,
    "elapsed_min": (time.time() - START_TIME) / 60,
}
with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

log(f"\n=== INFERENCE {'COMPLETE' if not missing_chunks else 'PARTIAL'} ===")

# List output files
for root, dirs, files in os.walk(WORK):
    for fname in sorted(files):
        fp = os.path.join(root, fname)
        sz = os.path.getsize(fp) / 1e6
        log(f"  {os.path.relpath(fp, WORK)}  ({sz:.1f} MB)")
