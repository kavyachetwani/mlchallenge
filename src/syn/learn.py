"""Learn the match-noise model and the decoy-operation mix from LABELLED train pairs (raw text).

Input rows: s1_name, s1_addr, c_name, c_addr, src ("2"/"3"), tag ("MATCH" / "DECOY").
Output: a JSON-able dict of rates, distributions and small vocabularies (all learned, nothing hand-written).
Counts are kept separately per field (name / address) and per source (S2 / S3).
"""
import re
from collections import Counter, defaultdict

from rapidfuzz.distance import Levenshtein

from textops import (align, case_class, fold, house_number, inversions, is_abbrev, split_addr, street_comp, toks)

DIGIT_TPL = re.compile(r"\d+")
WEB_RE = re.compile(r"(^@)|(\.(com|net|org|in|co|fr|biz|info)\b)|(^www\.)", re.I)


def _norm(c):
    """Counter -> probability dict (sorted by frequency)."""
    n = sum(c.values()) or 1
    return {k: round(v / n, 5) for k, v in c.most_common()}


def _top(c, k):
    """Top-k of a counter as [[key, count]]."""
    return [[k_, v] for k_, v in c.most_common(k)]


def char_ops(x, y, conf, ops):
    """Accumulate character edit operations turning token x into token y (raw case-folded, accents kept):
    substitutions (with a confusion table), insertions, deletions; two crossed substitutions of adjacent characters
    count as one transposition."""
    x, y = x.lower(), y.lower()
    eo = Levenshtein.editops(x, y)
    k = 0
    eo = list(eo)
    while k < len(eo):
        t, i, j = eo[k]
        if (t == "replace" and k + 1 < len(eo) and eo[k + 1][0] == "replace" and eo[k + 1][1] == i + 1
                and eo[k + 1][2] == j + 1 and x[i] == y[j + 1] and x[i + 1] == y[j]):
            ops["transpose"] += 1; k += 2; continue
        if t == "replace":
            ops["sub"] += 1; conf[x[i] + ">" + y[j]] += 1
        elif t == "insert":
            ops["ins"] += 1; conf["+" + y[j]] += 1
        else:
            ops["del"] += 1
        k += 1


class NameStats:
    """Accumulator of name-noise statistics for one (source, tag)."""

    def __init__(self):
        self.n = 0
        self.c = Counter()                      # event counters (pairs)
        self.case = Counter(); self.conf = Counter(); self.ops = Counter(); self.ops_per_typo = Counter()
        self.added = Counter(); self.dropped = Counter(); self.add_pos = Counter(); self.alias_link = Counter()
        self.alias_junk = Counter(); self.num_tpl = Counter(); self.web_tpl = Counter(); self.swap = Counter()
        self.tok_n = 0; self.tok_typo = 0; self.tok_abbrev = 0; self.tok_drop = 0; self.tok_weak = 0
        self.n_add_hist = Counter()

    def add(self, a_raw, b_raw):
        """Update with one (S1 name, candidate name) pair."""
        self.n += 1
        self.case[case_class(b_raw) if b_raw != a_raw else "same"] += 1
        if "  " in b_raw:
            self.c["double_space"] += 1
        if re.search(r"\w[,.]?-\w", b_raw) and not re.search(r"\w[,.]?-\w", a_raw):
            self.c["hyphen_join"] += 1
        if WEB_RE.search(b_raw.strip()) and " " not in b_raw.strip():
            self.c["web"] += 1
            tpl = re.sub(r"[a-z0-9']+", "w", fold(b_raw.strip()))
            self.web_tpl[tpl] += 1
            return
        a, b = toks(a_raw), toks(b_raw)
        pairs, ua, ub = align(a, b)
        # alias "<junk> <link> <S1 name>" : unaligned candidate prefix ending in a link word, S1 mostly aligned after it
        first = min(j for _, j, _ in pairs) if pairs else None
        pre = [b[j] for j in ub if first is not None and j < first]
        if len(pre) >= 2 and len(pairs) >= 0.5 * len(a):
            self.c["alias"] += 1
            self.alias_link[" ".join(pre[1:])] += 1
            self.alias_junk[pre[0]] += 1
        if len(b) > len(set(b)):
            self.c["dup_token"] += 1
        if inversions(pairs):
            self.c["reorder"] += 1
        self.tok_n += len(a)
        for i, j, k in pairs:
            if k == "typo":
                self.tok_typo += 1
                before = sum(self.ops.values())
                char_ops(a_raw_tok(a_raw, a[i]), a_raw_tok(b_raw, b[j]), self.conf, self.ops)
                self.ops_per_typo[min(sum(self.ops.values()) - before, 5)] += 1
            elif k == "abbrev":
                self.tok_abbrev += 1
            elif k == "weak":
                self.tok_weak += 1
        self.tok_drop += len(ua)
        # numeric junk added to the name ("(ID: 26516)", "#74805")
        for j in ub:
            if any(ch.isdigit() for ch in b[j]):
                m = re.search(r"[\(\[#]?\s*(?:[A-Za-z]+:?\s*)?#?\d+[\)\]]?", b_raw)
                self.num_tpl[DIGIT_TPL.sub("<N>", m.group()) if m else "<N>"] += 1
        words = [j for j in ub if not any(ch.isdigit() for ch in b[j])]
        self.n_add_hist[min(len(words), 4)] += 1
        for j in words:
            self.added[b[j]] += 1
            self.add_pos["prefix" if j == 0 else "suffix" if j == len(b) - 1 else "middle"] += 1
        for i in ua:
            self.dropped[a[i]] += 1
        if len(ua) == 1 and len(words) == 1:
            self.swap[a[ua[0]] + ">" + b[words[0]]] += 1

    def to_dict(self):
        """Rates and distributions."""
        n = max(self.n, 1); t = max(self.tok_n, 1)
        return {"pairs": self.n, "case": _norm(self.case), "pair_rates": {k: round(v / n, 5) for k, v in self.c.items()},
                "tok_typo_rate": round(self.tok_typo / t, 5), "tok_abbrev_rate": round(self.tok_abbrev / t, 5),
                "tok_weak_rate": round(self.tok_weak / t, 5), "tok_drop_rate": round(self.tok_drop / t, 5),
                "char_ops": _norm(self.ops), "ops_per_typo": _norm(self.ops_per_typo), "confusion": _top(self.conf, 400),
                "n_added_words": _norm(self.n_add_hist), "add_pos": _norm(self.add_pos),
                "added_words": _top(self.added, 300), "dropped_words": _top(self.dropped, 300), "swaps": _top(self.swap, 200),
                "alias_link": _top(self.alias_link, 30), "alias_junk": _top(self.alias_junk, 300),
                "num_templates": _top(self.num_tpl, 30), "web_templates": _top(self.web_tpl, 20)}


def a_raw_tok(raw, folded_tok):
    """The raw (accented, lower-cased) spelling of a folded token inside a raw string (best effort)."""
    for w in re.findall(r"[^\W_]+", raw.lower(), re.UNICODE):
        if fold(w) == folded_tok:
            return w
    return folded_tok


class AddrStats:
    """Accumulator of address-noise statistics for one (source, tag)."""

    def __init__(self):
        self.n = 0
        self.c = Counter(); self.case = Counter(); self.hn = Counter(); self.hn_delta = Counter()
        self.junk = Counter(); self.abbr = Counter(); self.ncomp_delta = Counter(); self.hn_prefix = Counter()
        self.tok_n = 0; self.tok_typo = 0; self.tok_abbrev = 0; self.conf = Counter(); self.ops = Counter()

    def add(self, a_raw, b_raw):
        """Update with one (S1 address, candidate address) pair."""
        self.n += 1
        if not (b_raw or "").strip():
            self.c["empty"] += 1; return
        self.case[case_class(b_raw) if b_raw != a_raw else "same"] += 1
        ca, cb = split_addr(a_raw), split_addr(b_raw)
        fa, fb = [fold(x) for x in ca], [fold(x) for x in cb]
        self.ncomp_delta[max(-3, min(3, len(cb) - len(ca)))] += 1
        # component order: order of best-matching components
        order = []
        for x in fb:
            sims = [len(set(x.split()) & set(y.split())) for y in fa]
            if sims and max(sims) > 0:
                order.append(sims.index(max(sims)))
        if any(order[k] > order[k + 1] for k in range(len(order) - 1)):
            self.c["comp_reorder"] += 1
        # component swap: a non-street S1 component with no word in the candidate, while the candidate has a
        # letter-only component sharing no word with the S1 (e.g. city Florala -> Lockhart)
        ks_a = street_comp(ca); ks_b = street_comp(cb)
        all_b = set(" ".join(fb).replace(",", " ").split()); all_a = set(" ".join(fa).replace(",", " ").split())
        lost = [x for i, x in enumerate(fa) if i != ks_a and not (set(x.split()) & all_b)]
        new = [x for i, x in enumerate(fb) if i != ks_b and not any(ch.isdigit() for ch in x) and not (set(x.split()) & all_a)]
        nw = [w for x in new for w in x.split()]
        # a component only re-spelled (state code <-> full name, AL -> Alabama) is abbreviation noise, not a swap
        lost = [x for x in lost if not any(is_abbrev(a, b) or is_abbrev(b, a) for a in x.split() for b in nw)]
        new = [x for x in new if not any(is_abbrev(a, b) or is_abbrev(b, a) for b in x.split()
                                          for y in fa for a in y.split())]
        if lost and new:
            self.c["comp_swap"] += 1
        elif new:
            self.c["comp_add"] += 1
        # house number
        ha, ka = house_number(a_raw); hb, kb = house_number(b_raw)
        if ha is not None:
            if hb is None:
                self.hn["missing"] += 1
            elif hb == ha:
                first = cb[kb].split()[0] if kb >= 0 and cb[kb].split() else ""
                if first.startswith("#") or first.lower().startswith(("no", "nº")):
                    self.hn["same_prefixed"] += 1; self.hn_prefix[re.sub(r"\d+", "<N>", first)] += 1
                elif re.match(r"0+\d", first):
                    self.hn["same_zero_pad"] += 1
                elif re.match(r"\d+[A-Za-z]$", first):
                    self.hn["same_letter"] += 1
                elif re.match(r"\d+-\d+", first):
                    self.hn["same_range"] += 1
                else:
                    self.hn["same"] += 1
            else:
                sa, sb = str(ha), str(hb)
                if len(sb) < len(sa) and sa.endswith(sb):
                    self.hn["truncated"] += 1
                else:
                    self.hn["shifted"] += 1
                    self.hn_delta[max(-50, min(50, hb - ha))] += 1
        # junk tokens / components added (templated with digits -> N)
        a_set = set(toks(a_raw))
        for i, comp in enumerate(cb):
            t = toks(comp)
            if i != kb and t and len(t) <= 3 and not (set(t) & a_set) and any(ch.isdigit() for ch in comp):
                self.junk[re.sub(r"\d+", "<N>", comp.strip())] += 1
        a, b = toks(a_raw), toks(b_raw)
        pairs, ua, ub = align(a, b)
        self.tok_n += len(a)
        for i, j, k in pairs:
            if k == "typo" and not a[i].isdigit():
                self.tok_typo += 1
                char_ops(a_raw_tok(a_raw, a[i]), a_raw_tok(b_raw, b[j]), self.conf, self.ops)
            elif k == "abbrev":
                self.tok_abbrev += 1; self.abbr[a[i] + ">" + b[j]] += 1
        self.c["drop_tokens"] += len(ua); self.c["add_tokens"] += len(ub)

    def to_dict(self):
        """Rates and distributions."""
        n = max(self.n, 1); t = max(self.tok_n, 1)
        return {"pairs": self.n, "case": _norm(self.case), "pair_rates": {k: round(v / n, 5) for k, v in self.c.items()},
                "hn": _norm(self.hn), "hn_delta": _norm(self.hn_delta), "hn_prefix": _top(self.hn_prefix, 20),
                "junk_components": _top(self.junk, 50), "abbrev_pairs": _top(self.abbr, 300),
                "tok_typo_rate": round(self.tok_typo / t, 5), "tok_abbrev_rate": round(self.tok_abbrev / t, 5),
                "char_ops": _norm(self.ops), "confusion": _top(self.conf, 300), "ncomp_delta": _norm(self.ncomp_delta)}


def decoy_ops(s1_name, s1_addr, c_name, c_addr):
    """Classify which generator operations explain a labelled decoy: returns a sorted tuple of op names and
    details (added-word positions, house-number delta)."""
    a, b = toks(s1_name), toks(c_name)
    pairs, ua, ub = align(a, b)
    ops, det = set(), {}
    words = [j for j in ub if not any(ch.isdigit() for ch in b[j])]
    good = [p for p in pairs if p[2] in ("exact", "typo", "abbrev")]
    if len(good) == 0 or len(good) < 0.5 * len(a):
        ops.add("name_other")
    else:
        if ua and words:
            ops.add("name_swap")
        elif words:
            ops.add("name_add")
            det["add_pos"] = ["prefix" if j == 0 else "suffix" if j == len(b) - 1 else "middle" for j in words]
            det["n_add"] = len(words)
        elif ua:
            ops.add("name_drop")
    ha, ka = house_number(s1_addr); hb, kb = house_number(c_addr)
    if ha is not None and hb is not None and ha != hb:
        ops.add("hn_shift"); det["hn_delta"] = max(-50, min(50, hb - ha))
    ca, cb = split_addr(s1_addr), split_addr(c_addr)
    if ka >= 0 and kb >= 0:
        sa = set(t for t in toks(ca[ka]) if not t.isdigit()); sb = set(t for t in toks(cb[kb]) if not t.isdigit())
        if sa and sb and len(sa & sb) == 0:
            ops.add("street_diff")
    if not ops:
        ops.add("none")
    return tuple(sorted(ops)), det


def learn(rows):
    """rows: iterable of dicts (s1_name, s1_addr, c_name, c_addr, src, tag). Returns the noise model dict."""
    nm = defaultdict(NameStats); ad = defaultdict(AddrStats)
    combos = Counter(); add_pos = Counter(); n_add = Counter(); hn_delta = Counter(); n_dec = 0
    for r in rows:
        key = f"S{r['src']}"
        if r["tag"] == "MATCH":
            nm[key].add(r["s1_name"] or "", r["c_name"] or "")
            ad[key].add(r["s1_addr"] or "", r["c_addr"] or "")
        elif r["tag"] == "DECOY":
            n_dec += 1
            ops, det = decoy_ops(r["s1_name"] or "", r["s1_addr"] or "", r["c_name"] or "", r["c_addr"] or "")
            combos["+".join(ops)] += 1
            for p in det.get("add_pos", []):
                add_pos[p] += 1
            if "n_add" in det:
                n_add[det["n_add"]] += 1
            if "hn_delta" in det:
                hn_delta[det["hn_delta"]] += 1
            # decoys also carry match-style noise on top: learn it from them too (name/address of decoys)
            nm[key + "_decoy"].add(r["s1_name"] or "", r["c_name"] or "")
            ad[key + "_decoy"].add(r["s1_addr"] or "", r["c_addr"] or "")
    return {"name": {k: v.to_dict() for k, v in nm.items()}, "addr": {k: v.to_dict() for k, v in ad.items()},
            "decoy": {"pairs": n_dec, "combos": _norm(combos), "add_pos": _norm(add_pos), "n_add": _norm(n_add),
                      "hn_delta": _norm(hn_delta)}}
