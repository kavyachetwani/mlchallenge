"""
Country-agnostic text normalisation for entity resolution.
Handles business names and addresses across EN/FR/IN conventions.
"""
import re
import unicodedata

import polars as pl


# --- legal suffix stripping via cleanco ---
try:
    from cleanco import basename
except ImportError:
    def basename(name):
        """Fallback: return name unchanged if cleanco not installed."""
        return name


# --- address abbreviation maps (hand-written, allowed per rules) ---
ADDR_ABBREVS = {
    # English
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "ln": "lane", "dr": "drive", "ct": "court", "cir": "circle",
    "pl": "place", "sq": "square", "hwy": "highway", "pkwy": "parkway",
    "nr": "near", "opp": "opposite", "apt": "apartment",
    # French
    "av": "avenue", "bd": "boulevard", "r": "rue", "imp": "impasse",
    "all": "allee", "fg": "faubourg", "fbg": "faubourg",
    "ch": "chemin", "rte": "route", "crs": "cours",
}

# Compile pattern: match whole words only
_ABBREV_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in sorted(ADDR_ABBREVS, key=len, reverse=True)) + r')\b'
)

# Postal code patterns
_POSTAL_RE = re.compile(
    r'\b(\d{6})\b'           # India 6-digit
    r'|\b(\d{5}(?:-\d{4})?)\b'  # US/FR 5-digit (optional +4)
    r'|\b(\d{3}\s\d{3})\b'      # India spaced
)

# House number: digits at start of address, optionally with letter suffix
_HOUSE_NUM_RE = re.compile(r'^(\d+[a-z]?)\b')

# Junk patterns to strip
_JUNK_RE = re.compile(r'<<|>>|unit\s+unit', re.IGNORECASE)
_LANDMARK_RE = re.compile(r'\b(near|opp|opposite|behind|beside|next\s+to)\s+.*$', re.IGNORECASE)


def strip_accents(text):
    """Remove combining marks via NFKD decomposition."""
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def normalise_text(text):
    """Base normalisation: NFKD + strip accents + casefold + clean punctuation."""
    if text is None or text == "":
        return ""
    text = strip_accents(text)
    text = text.casefold()
    text = text.replace('&', ' and ')
    text = _JUNK_RE.sub(' ', text)
    # Keep alphanumeric, spaces, hyphens
    text = re.sub(r'[^\w\s\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalise_name(name):
    """Normalise a business name: base norm + legal suffix stripping."""
    if name is None or name == "":
        return "", ""
    norm = normalise_text(name)
    # Extract legal form before stripping
    stripped = basename(norm)
    legal_form = norm.replace(stripped, "").strip() if stripped != norm else ""
    return stripped.strip(), legal_form


def normalise_address(addr):
    """Normalise an address: base norm + abbreviation expansion + extraction."""
    if addr is None or addr == "":
        return "", "", "", ""
    norm = normalise_text(addr)
    # Strip landmark phrases
    norm = _LANDMARK_RE.sub('', norm).strip()
    # Expand abbreviations
    norm = _ABBREV_PATTERN.sub(lambda m: ADDR_ABBREVS[m.group(0)], norm)
    # Extract postal code
    postal = ""
    m = _POSTAL_RE.search(norm)
    if m:
        postal = (m.group(1) or m.group(2) or m.group(3) or "").replace(" ", "")
    # Extract house number
    house_num = ""
    m = _HOUSE_NUM_RE.search(norm)
    if m:
        house_num = m.group(1)
    # City token: last significant word (heuristic)
    tokens = norm.split()
    city_token = tokens[-1] if tokens else ""
    return norm, postal, house_num, city_token


def sorted_tokens(text):
    """Sort tokens alphabetically for order-invariant comparison."""
    if not text:
        return ""
    return " ".join(sorted(text.split()))


def normalise_dataframe(df, name_col="entity_name", addr_col="entity_address"):
    """Apply all normalisation to a polars DataFrame. Returns df with new columns."""
    names = df[name_col].to_list()
    addrs = df[addr_col].to_list() if addr_col in df.columns else [""] * len(df)

    name_norms = []
    legal_forms = []
    addr_norms = []
    postals = []
    house_nums = []
    city_tokens = []

    for n in names:
        nn, lf = normalise_name(n if n is not None else "")
        name_norms.append(nn)
        legal_forms.append(lf)

    for a in addrs:
        an, pc, hn, ct = normalise_address(a if a is not None else "")
        addr_norms.append(an)
        postals.append(pc)
        house_nums.append(hn)
        city_tokens.append(ct)

    # Build sorted variants
    name_sorteds = [sorted_tokens(n) for n in name_norms]
    addr_sorteds = [sorted_tokens(a) for a in addr_norms]

    result = df.with_columns([
        pl.Series("name_raw", [normalise_text(n) if n else "" for n in names]),
        pl.Series("name_norm", name_norms),
        pl.Series("name_sorted", name_sorteds),
        pl.Series("legal_form", legal_forms),
        pl.Series("addr_norm", addr_norms),
        pl.Series("addr_sorted", addr_sorteds),
        pl.Series("postal_code", postals),
        pl.Series("house_number", house_nums),
        pl.Series("city_token", city_tokens),
    ])
    return result
