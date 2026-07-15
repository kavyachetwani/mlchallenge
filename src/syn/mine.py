"""Label-free vocabulary mining for a target country T from its own S1 and S2/S3 text only.

Each T pool record is paired with its blocking rank-1 S1 (reverse-dense rank 1: no model scores, no labels). Pairs with
high name similarity are aligned; unaligned candidate words are ADDED words, a single dropped S1 word next to a
single added word is a SWAP pair. Fully automatic: frequency ranking, no manual edits.
Also builds T's street / address-component / legal-suffix pools from T's S1 records.
"""
import re
from collections import Counter, defaultdict

from rapidfuzz import fuzz

from textops import align, fold, house_number, split_addr, street_comp, toks


def doc_freq(names):
    """Number of distinct names each folded token appears in (standalone)."""
    df = Counter()
    for n in set(names):
        df.update(set(toks(n)))
    return df


def mine_pairs(pairs, junk, cutoff, min_df, df, n_add=500, n_swap=300):
    """pairs: iterable of (s1_name, s1_addr, c_name, c_addr). Returns added words, swap pairs, address abbreviations
    and per-word house-number co-occurrence (same vs different first house number), all ranked by frequency."""
    added, swaps, abbr = Counter(), Counter(), Counter()
    hn_same, hn_diff = Counter(), Counter()
    kept = 0
    for s1n, s1a, cn, ca in pairs:
        a, b = toks(s1n), toks(cn)
        if not a or not b or fuzz.token_set_ratio(" ".join(a), " ".join(b)) < cutoff:
            continue
        kept += 1
        al, ua, ub = align(a, b)
        ha, _ = house_number(s1a); hb, _ = house_number(ca)
        same = ha is not None and hb is not None and ha == hb
        words = [b[j] for j in ub if b[j].isalpha() and len(b[j]) >= 2 and b[j] not in junk]
        for w in words:
            added[w] += 1
            (hn_same if same else hn_diff)[w] += 1
        drop = [a[i] for i in ua if a[i].isalpha()]
        weak = [(a[i], b[j]) for i, j, k in al if k == "weak" and fuzz.ratio(a[i], b[j]) < 60]
        if len(drop) == 1 and len(words) == 1:
            swaps[(drop[0], words[0])] += 1
        for x, y in weak:
            if x.isalpha() and y.isalpha() and y not in junk:
                swaps[(x, y)] += 1
        # address abbreviations (match noise), from aligned address tokens
        aa, bb = toks(s1a), toks(ca)
        for i, j, k in align(aa, bb)[0]:
            if k == "abbrev":
                abbr[(aa[i], bb[j])] += 1
    add_list = [[w, c, hn_same[w], hn_diff[w]] for w, c in added.most_common() if df.get(w, 0) >= min_df][:n_add]
    swap_list = [[x, y, c] for (x, y), c in swaps.most_common() if df.get(y, 0) >= min_df and x != y][:n_swap]
    return {"pairs_kept": kept, "added": add_list, "swaps": swap_list,
            "addr_abbrev": [[x, y, c] for (x, y), c in abbr.most_common(300) if c >= 3]}


def pools(s1_rows, n_street=50000, n_comp=3000):
    """T's own S1 pools: street texts (street component without its house number), other address components
    (cities, regions), and legal suffix runs (trailing name tokens that mostly occur in final position)."""
    street, comp = Counter(), Counter()
    last, anypos, runs = Counter(), Counter(), Counter()
    for name, addr in s1_rows:
        cs = split_addr(addr)
        k = street_comp(cs)
        for i, c in enumerate(cs):
            if i == k:
                t = c.split()
                rest = " ".join(t[1:]) if t and any(ch.isdigit() for ch in t[0]) else c
                if any(ch.isalpha() for ch in rest):
                    street[rest] += 1
            elif not any(ch.isdigit() for ch in c):
                comp[c] += 1
        w = (name or "").split()
        f = [fold(x).strip(".,()") for x in w]
        for x in set(f):
            anypos[x] += 1
        if f:
            last[f[-1]] += 1
    legal = {x for x, c in last.items() if c >= 50 and c >= 0.7 * anypos[x] and x.replace(".", "").isalpha()}
    for name, _ in s1_rows:
        w = (name or "").split()
        k = len(w)
        while k > 0 and fold(w[k - 1]).strip(".,()") in legal:
            k -= 1
        if k < len(w):
            runs[" ".join(w[k:])] += 1
    return {"streets": [s for s, _ in street.most_common(n_street)], "components": [[c, n] for c, n in comp.most_common(n_comp)],
            "legal_tokens": sorted(legal), "legal_runs": [[r, n] for r, n in runs.most_common(100)]}
