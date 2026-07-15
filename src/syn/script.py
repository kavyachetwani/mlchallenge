"""Label-free "other script" variants for a target country: which Latin words appear written in another script
(e.g. Devanagari) in that country's pool records, and how often a record is written that way.

Mined from blocking rank-1 pairs (pool record -> its reverse-dense rank-1 S1), no labels: for every non-Latin word in
the pool text, count the S1's Latin tokens that are absent from the pool side; the Latin word chosen maximises
    co-occurrence * (0.5 + JaroWinkler(rule_transliteration(word), latin))
(the same scoring as his translit.py, but on unlabelled rank-1 pairs instead of ground-truth matches).
Rule transliteration: indic_transliteration (MIT) to IAST, accents folded. Countries with no non-Latin text
(France, US) produce an empty table and the operation is inactive.
"""
import re
import unicodedata
from collections import Counter, defaultdict

from rapidfuzz.distance import JaroWinkler

from textops import fold, toks

NONLATIN_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def is_nonlatin(w):
    """True if the word has a letter outside the Latin script."""
    return any(c.isalpha() and not unicodedata.name(c, "LATIN").startswith("LATIN") for c in w)


def nonlatin_words(s):
    """Non-Latin words of a string (joiners kept inside words)."""
    return [w for w in re.findall(r"[^\s,.;:()\[\]/#&'\"-]+", s or "") if is_nonlatin(w)]


def rule_translit(w):
    """Rule-based romanisation of one Indic word (IAST, accents folded); the word itself if unsupported."""
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        blocks = [(0x0900, 0x097F, sanscript.DEVANAGARI), (0x0980, 0x09FF, sanscript.BENGALI),
                  (0x0A00, 0x0A7F, sanscript.GURMUKHI), (0x0A80, 0x0AFF, sanscript.GUJARATI),
                  (0x0B00, 0x0B7F, sanscript.ORIYA), (0x0B80, 0x0BFF, sanscript.TAMIL),
                  (0x0C00, 0x0C7F, sanscript.TELUGU), (0x0C80, 0x0CFF, sanscript.KANNADA),
                  (0x0D00, 0x0D7F, sanscript.MALAYALAM)]
        o = ord(w[0])
        for lo, hi, sc in blocks:
            if lo <= o <= hi:
                return fold(transliterate(w, sc, sanscript.IAST)).replace("a ", " ").rstrip("a") or w
    except Exception:
        pass
    return fold(w)


def mine_script(pairs, min_count=3, min_share=0.3):
    """pairs: iterable of (s1_name, s1_addr, c_name, c_addr) rank-1 pairs of one country.
    Returns {latin: [[nonlatin, count], ...]} and record-level rates of non-Latin names / addresses."""
    co, tot = defaultdict(Counter), Counter()
    n = n_name = n_addr = 0
    for s1n, s1a, cn, ca in pairs:
        n += 1
        for lat, other, fld in ((s1n, cn, "name"), (s1a, ca, "addr")):
            ws = set(nonlatin_words(other))
            if not ws:
                continue
            if fld == "name":
                n_name += 1
            else:
                n_addr += 1
            lt = set(toks(lat)) - set(t for t in toks(other) if not is_nonlatin(t))
            lt = {t for t in lt if t.isalpha() and len(t) > 1}
            if not lt:
                continue
            for w in ws:
                tot[w] += 1
                co[w].update(lt)
    table = defaultdict(list)
    for w, c in co.items():
        if tot[w] < min_count:
            continue
        rule = rule_translit(w)
        best, best_s = None, 0.0
        for l, k in c.most_common(15):
            s = k * (0.5 + JaroWinkler.similarity(rule, l))
            if s > best_s:
                best, best_s = l, s
        if best is not None and c[best] >= min_share * tot[w]:
            table[best].append([w, tot[w]])
    rates = {"records": n, "p_name": round(n_name / max(n, 1), 5), "p_addr": round(n_addr / max(n, 1), 5)}
    return dict(table), rates
