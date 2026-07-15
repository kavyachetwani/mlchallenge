"""Text primitives for the synthetic-pair generator: accent folding, tokenising, address parsing, token alignment.

Everything is language-agnostic: no word lists, only character similarity, digits and positions.
Accent folding uses unicodedata NFKD + dropping combining marks (no Unidecode, which is GPL).
"""
import re
import unicodedata

from rapidfuzz import fuzz

TYPO_SIM = 75          # rapidfuzz ratio (0-100) at or above which two different tokens are a typo pair
ALIGN_SIM = 50         # below this two tokens are unrelated (unless one abbreviates the other)
TOK_RE = re.compile(r"[^\W_]+", re.UNICODE)
NUM_RE = re.compile(r"\d+")


def fold(s):
    """Lower-case, strip accents (NFKD, drop combining marks)."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def toks(s):
    """Folded alphanumeric tokens of a string (punctuation and '#' dropped)."""
    return TOK_RE.findall(fold(s))


def case_class(s):
    """Case style of a raw string: upper / lower / title / mixed / none (no letters)."""
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return "none"
    if all(c.isupper() for c in letters):
        return "upper"
    if all(c.islower() for c in letters):
        return "lower"
    words = [w for w in s.split() if w[:1].isalpha()]
    if words and all(w[0].isupper() and (len(w) == 1 or not w[1:].isupper()) for w in words):
        return "title"
    return "mixed"


def is_abbrev(short, long):
    """True if `short` abbreviates `long`: prefix truncation, or consonant skeleton / ordered subsequence starting
    with the same letter, at most 60% of its length."""
    if not short or not long or len(short) >= len(long) or len(short) > 0.6 * len(long) + 0.01:
        return False
    if short[0] != long[0]:
        return False
    if long.startswith(short):
        return True
    it = iter(long)
    return all(c in it for c in short)


def align(a, b):
    """Greedy one-to-one alignment of token lists a (S1) and b (candidate) by character similarity.

    Returns (pairs, un_a, un_b): pairs = [(i, j, kind)] with kind in {exact, typo, weak, abbrev};
    un_a / un_b = unaligned positions. Edges are taken best-first; weak = ALIGN_SIM <= sim < TYPO_SIM."""
    edges = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x == y:
                edges.append((200, i, j, "exact"))
                continue
            s = fuzz.ratio(x, y)
            if s >= TYPO_SIM:
                edges.append((100 + s, i, j, "typo"))
            elif is_abbrev(y, x) or is_abbrev(x, y):
                edges.append((99, i, j, "abbrev"))
            elif s >= ALIGN_SIM:
                edges.append((s, i, j, "weak"))
    edges.sort(key=lambda e: (-e[0], e[1], e[2]))
    ua, ub, pairs = set(range(len(a))), set(range(len(b))), []
    for _, i, j, k in edges:
        if i in ua and j in ub:
            ua.discard(i); ub.discard(j); pairs.append((i, j, k))
    return sorted(pairs), sorted(ua), sorted(ub)


def inversions(pairs):
    """Number of order inversions among aligned pairs (0 = candidate keeps the S1 token order)."""
    js = [j for _, j, _ in sorted(pairs)]
    return sum(1 for x in range(len(js)) for y in range(x + 1, len(js)) if js[x] > js[y])


def split_addr(addr):
    """Address components (comma separated, stripped, empty dropped)."""
    return [c.strip() for c in (addr or "").split(",") if c.strip()]


def street_comp(comps):
    """Index of the street component: the first component whose first token contains a digit and that also has
    letters (e.g. '5607 Locust Way', '#2676 MESIBOV ROAD'); else the first component with letters and a digit; else -1."""
    for k, c in enumerate(comps):
        t = c.split()
        if t and any(ch.isdigit() for ch in t[0]) and any(ch.isalpha() for ch in c[len(t[0]):]):
            return k
    for k, c in enumerate(comps):
        if any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c):
            return k
    return -1


def house_number(addr):
    """(house number as int or None, street component index) of a raw address: the first digit run inside the
    street component (it may follow a prefix such as 'H.No.' or 'Plot No')."""
    comps = split_addr(addr)
    k = street_comp(comps)
    if k < 0:
        return None, -1
    m = NUM_RE.search(comps[k])
    return (int(m.group()) if m and len(m.group()) < 9 else None), k


def edit_number(comp, fn):
    """Rewrite the first digit run of a component with fn(digits) -> text (in place, prefix/suffix kept)."""
    m = NUM_RE.search(comp)
    if not m:
        return comp
    return comp[:m.start()] + fn(m.group()) + comp[m.end():]
