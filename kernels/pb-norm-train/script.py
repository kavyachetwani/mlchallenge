"""
pb-norm-train: Read raw train TSVs, normalise all sources (S1, S2, S3) per country.
Outputs normalised parquet files split by country + ground truth parquet.
"""
import os
import sys
import json
import time
import re
import gc
import unicodedata

os.system("pip install -q polars cleanco anyascii")

import polars as pl

START = time.time()
OUT = "/kaggle/working"
DATA = "/kaggle/input/ml-challenge"
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)


def elapsed():
    """Seconds since start."""
    return time.time() - START


# ============================================================
# Discover data layout
# ============================================================
print("=== Dataset directory structure ===")
for root, dirs, files in os.walk("/kaggle/input"):
    level = root.replace("/kaggle/input", "").count(os.sep)
    indent = " " * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = " " * 2 * (level + 1)
    for f in files[:20]:
        size = os.path.getsize(os.path.join(root, f))
        print(f"{subindent}{f} ({size/1e6:.1f} MB)")
    if len(files) > 20:
        print(f"{subindent}... and {len(files)-20} more")


def find_tsvs(base_dir):
    """Find all TSV files recursively."""
    tsvs = {}
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith('.tsv'):
                tsvs[f] = os.path.join(root, f)
    return tsvs

tsvs = find_tsvs("/kaggle/input")
print(f"\nFound TSVs: {list(tsvs.keys())}")


# ============================================================
# Normalisation functions
# ============================================================
ADDR_ABBREVS = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "ln": "lane", "dr": "drive", "ct": "court", "cir": "circle",
    "pl": "place", "sq": "square", "hwy": "highway", "pkwy": "parkway",
    "nr": "near", "opp": "opposite", "apt": "apartment",
    "av": "avenue", "bd": "boulevard", "r": "rue", "imp": "impasse",
    "all": "allee", "fg": "faubourg", "fbg": "faubourg",
    "ch": "chemin", "rte": "route", "crs": "cours",
}

_ABBREV_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in sorted(ADDR_ABBREVS, key=len, reverse=True)) + r')\b'
)
_POSTAL_RE = re.compile(r'\b(\d{6})\b|\b(\d{5}(?:-\d{4})?)\b|\b(\d{3}\s\d{3})\b')
_HOUSE_NUM_RE = re.compile(r'^(\d+[a-z]?)\b')
_JUNK_RE = re.compile(r'<<|>>|unit\s+unit', re.IGNORECASE)
_LANDMARK_RE = re.compile(r'\b(near|opp|opposite|behind|beside|next\s+to)\s+.*$', re.IGNORECASE)

try:
    from cleanco import basename
except ImportError:
    def basename(name):
        return name


def strip_accents(text):
    """Remove combining marks via NFKD decomposition."""
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def normalise_text(text):
    """Base normalisation: NFKD + strip accents + casefold + clean."""
    if text is None or text == "":
        return ""
    text = str(text)
    text = strip_accents(text)
    text = text.casefold()
    text = text.replace('&', ' and ')
    text = _JUNK_RE.sub(' ', text)
    text = re.sub(r'[^\w\s\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalise_name(name):
    """Normalise business name: base norm + legal suffix stripping."""
    if name is None or name == "":
        return "", ""
    norm = normalise_text(name)
    stripped = basename(norm)
    legal_form = norm.replace(stripped, "").strip() if stripped != norm else ""
    return stripped.strip(), legal_form


def normalise_address(addr):
    """Normalise address: expand abbreviations, extract postal/house/city."""
    if addr is None or addr == "":
        return "", "", "", ""
    norm = normalise_text(addr)
    norm = _LANDMARK_RE.sub('', norm).strip()
    norm = _ABBREV_PATTERN.sub(lambda m: ADDR_ABBREVS[m.group(0)], norm)
    postal = ""
    m = _POSTAL_RE.search(norm)
    if m:
        postal = (m.group(1) or m.group(2) or m.group(3) or "").replace(" ", "")
    house_num = ""
    m = _HOUSE_NUM_RE.search(norm)
    if m:
        house_num = m.group(1)
    tokens = norm.split()
    city_token = tokens[-1] if tokens else ""
    return norm, postal, house_num, city_token


def sorted_tokens(text):
    """Sort tokens alphabetically for order-invariant comparison."""
    if not text:
        return ""
    return " ".join(sorted(text.split()))


def process_chunk(names, addrs):
    """Normalise parallel lists of names and addresses."""
    name_raws, name_norms, name_sorteds, legal_forms = [], [], [], []
    addr_norms, addr_sorteds, postals, house_nums, city_tokens = [], [], [], [], []

    for i in range(len(names)):
        n = names[i] if names[i] is not None else ""
        a = addrs[i] if addrs[i] is not None else ""

        nr = normalise_text(n)
        nn, lf = normalise_name(n)
        name_raws.append(nr)
        name_norms.append(nn)
        name_sorteds.append(sorted_tokens(nn))
        legal_forms.append(lf)

        an, pc, hn, ct = normalise_address(a)
        addr_norms.append(an)
        addr_sorteds.append(sorted_tokens(an))
        postals.append(pc)
        house_nums.append(hn)
        city_tokens.append(ct)

        if (i + 1) % 500000 == 0:
            print(f"    Normalised {i+1}/{len(names)} ({elapsed():.0f}s)")

    return name_raws, name_norms, name_sorteds, legal_forms, addr_norms, addr_sorteds, postals, house_nums, city_tokens


# ============================================================
# Identify train TSVs
# ============================================================
def parse_tsv_name(fname):
    """Extract split and source from filename."""
    fl = fname.lower().replace("-", "_")
    split = "train" if "train" in fl else "test"
    if "ground" in fl or "truth" in fl:
        return split, "ground_truth"
    for pattern, label in [("source1", "source1"), ("source_1", "source1"),
                            ("source2", "source2"), ("source_2", "source2"),
                            ("source3", "source3"), ("source_3", "source3")]:
        if pattern in fl:
            return split, label
    return split, "unknown"


train_tsvs = {}
gt_tsv = None
for fname, fpath in tsvs.items():
    split, source = parse_tsv_name(fname)
    if split == "train":
        if source == "ground_truth":
            gt_tsv = fpath
        elif source != "unknown":
            train_tsvs[source] = fpath

print(f"\nTrain TSVs: {train_tsvs}")
print(f"Ground truth: {gt_tsv}")


# ============================================================
# Process ground truth
# ============================================================
if gt_tsv:
    print(f"\n{'='*60}")
    print(f"Processing ground truth...")
    gt = pl.read_csv(gt_tsv, separator="\t", quote_char=None, infer_schema_length=10000)
    print(f"  Shape: {gt.shape}, Columns: {gt.columns}")
    print(f"  Sample:\n{gt.head(5)}")
    gt.write_parquet(f"{OUT}/train_ground_truth.parquet")
    print(f"  Saved ground truth ({len(gt)} rows)")

    # EDA
    gt_s1_col = gt.columns[0]
    gt_match_col = gt.columns[1]
    print(f"\n  EDA:")
    print(f"    Unique S1: {gt[gt_s1_col].n_unique()}")

    # Count empties
    n_empty = gt.filter(
        (pl.col(gt_match_col).is_null()) |
        (pl.col(gt_match_col).cast(pl.Utf8) == "") |
        (pl.col(gt_match_col).cast(pl.Utf8) == "None")
    ).height
    print(f"    Empty matches: {n_empty} ({100*n_empty/len(gt):.1f}%)")
    print(f"    With matches: {len(gt)-n_empty}")

    del gt
    gc.collect()


# ============================================================
# Process each train source per country
# ============================================================
metrics = {}

for source in ["source1", "source2", "source3"]:
    fpath = train_tsvs.get(source)
    if not fpath:
        print(f"\nNo file for train {source}, skipping")
        continue

    print(f"\n{'='*60}")
    print(f"Processing train_{source} ({elapsed():.0f}s)")

    df = pl.read_csv(fpath, separator="\t", quote_char=None, infer_schema_length=10000)
    print(f"  Shape: {df.shape}, Columns: {df.columns}")
    print(f"  Sample:\n{df.head(3)}")

    # Find columns
    name_col = None
    addr_col = None
    country_col = None
    id_col = None
    for c in df.columns:
        cl = c.lower()
        if "name" in cl and name_col is None:
            name_col = c
        if "address" in cl or "addr" in cl:
            addr_col = c
        if "country" in cl:
            country_col = c
        if "entity_id" in cl or (cl == "id" and id_col is None):
            id_col = c

    print(f"  ID: {id_col}, Name: {name_col}, Addr: {addr_col}, Country: {country_col}")

    if not country_col:
        print(f"  ERROR: no country column")
        continue

    countries = df[country_col].unique().to_list()
    print(f"  Countries: {countries}")

    for country in countries:
        country_safe = str(country).lower().strip().replace(" ", "_").replace("/", "_")
        out_path = f"{OUT}/norm_train_{source}_{country_safe}.parquet"

        if os.path.exists(out_path):
            print(f"  {country}: already done, skipping")
            continue

        print(f"\n  Processing {country}...")
        cdf = df.filter(pl.col(country_col) == country)
        print(f"    {len(cdf)} rows")

        names = cdf[name_col].to_list()
        addrs = cdf[addr_col].to_list() if addr_col else [""] * len(cdf)

        t0 = time.time()
        (name_raws, name_norms, name_sorteds, legal_forms,
         addr_norms, addr_sorteds, postals, house_nums, city_tokens) = process_chunk(names, addrs)

        cdf_norm = cdf.with_columns([
            pl.Series("name_raw", name_raws),
            pl.Series("name_norm", name_norms),
            pl.Series("name_sorted", name_sorteds),
            pl.Series("legal_form", legal_forms),
            pl.Series("addr_norm", addr_norms),
            pl.Series("addr_sorted", addr_sorteds),
            pl.Series("postal_code", postals),
            pl.Series("house_number", house_nums),
            pl.Series("city_token", city_tokens),
        ])

        cdf_norm.write_parquet(out_path)
        size_mb = os.path.getsize(out_path) / 1e6
        norm_time = time.time() - t0
        print(f"    Saved: {out_path} ({len(cdf_norm)} rows, {size_mb:.1f} MB, {norm_time:.0f}s)")
        print(f"    Sample:\n{cdf_norm.head(2)}")

        metrics[f"train_{source}_{country_safe}"] = {
            "rows": len(cdf_norm), "size_mb": round(size_mb, 1), "seconds": round(norm_time, 1)
        }

        del cdf, cdf_norm, names, addrs
        del name_raws, name_norms, name_sorteds, legal_forms
        del addr_norms, addr_sorteds, postals, house_nums, city_tokens
        gc.collect()

    del df
    gc.collect()

# Save metrics
metrics["runtime_seconds"] = round(elapsed(), 1)
with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2, default=str)

print(f"\n{'='*60}")
print(f"All train normalisation done in {elapsed():.0f}s")

print("\nOutput files:")
for f in sorted(os.listdir(OUT)):
    if f.endswith('.parquet') or f.endswith('.json'):
        size_mb = os.path.getsize(f"{OUT}/{f}") / 1e6
        print(f"  {f}: {size_mb:.1f} MB")
