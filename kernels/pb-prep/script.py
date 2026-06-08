"""
pb-prep: Convert all TSVs to parquet split by country.
Also computes and prints EDA statistics.
"""
import os
import json
import time
import gc

import polars as pl

START = time.time()
OUT = "/kaggle/working"
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)

# --- Discover dataset layout ---
print("=== Dataset directory structure ===")
for root, dirs, files in os.walk("/kaggle/input"):
    level = root.replace("/kaggle/input", "").count(os.sep)
    indent = " " * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = " " * 2 * (level + 1)
    for f in files[:30]:
        size = os.path.getsize(os.path.join(root, f))
        print(f"{subindent}{f} ({size/1e6:.1f} MB)")
    if len(files) > 30:
        print(f"{subindent}... and {len(files)-30} more files")

# --- Find all TSV files ---
def find_tsvs(base_dir):
    """Find all TSV files in the dataset directory tree."""
    tsvs = {}
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith('.tsv'):
                tsvs[f] = os.path.join(root, f)
    return tsvs

tsvs = find_tsvs("/kaggle/input")
print(f"\nFound TSVs: {list(tsvs.keys())}")

if not tsvs:
    # Try listing all files to debug
    print("\nNo TSVs found. All files:")
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            print(f"  {os.path.join(root, f)}")
    raise RuntimeError("No TSV files found in /kaggle/input")

# --- Identify split/source from filename ---
def parse_tsv_name(fname):
    """Extract split (train/test) and source (source1/2/3) from filename."""
    fname_lower = fname.lower().replace("-", "_")
    split = "train" if "train" in fname_lower else "test"
    for s in ["source1", "source_1", "source 1"]:
        if s in fname_lower:
            return split, "source1"
    for s in ["source2", "source_2", "source 2"]:
        if s in fname_lower:
            return split, "source2"
    for s in ["source3", "source_3", "source 3"]:
        if s in fname_lower:
            return split, "source3"
    if "ground" in fname_lower or "truth" in fname_lower:
        return "train", "ground_truth"
    return split, "unknown"

# --- Process each TSV ---
stats = {}

for fname, fpath in sorted(tsvs.items()):
    split, source = parse_tsv_name(fname)
    key = f"{split}_{source}"
    print(f"\n{'='*60}")
    print(f"Processing {fname} -> {key}")
    print(f"  Path: {fpath}")

    # Read with quote_char=None to handle embedded quotes
    df = pl.read_csv(fpath, separator="\t", quote_char=None, infer_schema_length=10000)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns}")
    print(f"  Dtypes: {df.dtypes}")
    print(f"  Sample:\n{df.head(3)}")

    if source == "ground_truth":
        # Save ground truth directly
        df.write_parquet(f"{OUT}/train_ground_truth.parquet")
        print(f"  Saved ground truth: {len(df)} rows")

        # EDA on ground truth
        s1_col = None
        for c in df.columns:
            if "s1" in c.lower() or "source1" in c.lower() or "source_1" in c.lower():
                s1_col = c
                break
        if s1_col is None:
            s1_col = df.columns[0]

        n_s1 = df[s1_col].n_unique()
        print(f"\n  Ground truth EDA:")
        print(f"    Total rows: {len(df)}")
        print(f"    Unique S1 entities: {n_s1}")
        print(f"    Avg matches per S1: {len(df)/max(n_s1,1):.2f}")

        match_counts = df.group_by(s1_col).agg(pl.len().alias("n_matches"))
        for q in [0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]:
            val = match_counts["n_matches"].quantile(q)
            print(f"    p{int(q*100):3d}: {val}")

        stats["ground_truth"] = {"rows": len(df), "unique_s1": n_s1, "columns": df.columns}
        del df
        gc.collect()
        continue

    # Identify country column
    country_col = None
    for c in df.columns:
        if "country" in c.lower():
            country_col = c
            break

    if country_col is None:
        print(f"  WARNING: no country column found, saving as single file")
        df.write_parquet(f"{OUT}/{key}.parquet")
        stats[key] = {"rows": len(df), "countries": ["all"]}
    else:
        countries = df[country_col].unique().to_list()
        vc = df[country_col].value_counts()
        print(f"  Countries: {countries}")
        print(f"  Value counts:\n{vc}")
        stats[key] = {"rows": len(df), "countries": [str(c) for c in countries], "country_counts": {}}

        for country in countries:
            country_df = df.filter(pl.col(country_col) == country)
            country_safe = str(country).lower().strip().replace(" ", "_").replace("/", "_")
            out_path = f"{OUT}/{key}_{country_safe}.parquet"
            country_df.write_parquet(out_path)
            stats[key]["country_counts"][str(country)] = len(country_df)
            print(f"  Saved {country}: {len(country_df)} rows")
            del country_df

    del df
    gc.collect()

# --- List all output files ---
print(f"\n{'='*60}")
print("Output files:")
for f in sorted(os.listdir(OUT)):
    if f.endswith('.parquet'):
        size_mb = os.path.getsize(f"{OUT}/{f}") / 1e6
        print(f"  {f}: {size_mb:.1f} MB")

# --- Save metrics ---
elapsed = time.time() - START
stats["runtime_seconds"] = round(elapsed, 1)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(stats, f, indent=2, default=str)
print(f"\nDone in {elapsed:.0f}s")
print(json.dumps(stats, indent=2, default=str))
