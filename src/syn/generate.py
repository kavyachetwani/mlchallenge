"""Synthetic labelled pairs for a target country T: positives = T's S1 + learned match noise; decoys = T's S1 +
learned decoy operations filled with T's automatically mined vocabulary, with match noise on top.

Domain randomisation: every rate is scaled per record by U(0.5, 1.5). The same code generates every country, so a
synthetic pair never looks synthetic "because it is country T" (anti-shortcut). Country is never an output feature;
it is only the key that picked the S1 rows and the vocabulary.
"""
import random
import re
import string

from textops import case_class, edit_number, fold, house_number, split_addr, street_comp

LETTERS = string.ascii_lowercase


def _pick(dist, rng):
    """Sample a key from a {key: prob} dict."""
    r, acc = rng.random(), 0.0
    for k, p in dist.items():
        acc += p
        if r < acc:
            return k
    return next(iter(dist)) if dist else None


def _pick_w(items, rng, power=0.5):
    """Sample from [[key, count, ...]] with probability ~ count**power."""
    if not items:
        return None
    ws = [max(it[1], 1) ** power for it in items]
    return rng.choices(items, weights=ws, k=1)[0][0]


def _delta(dist, rng, big):
    """Draw a house-number delta; the clipped +-50 buckets become a random large jump when big=True, and are
    excluded (renormalised) when big=False (match noise shifts are small)."""
    if not big:
        dist = {k: p for k, p in dist.items() if abs(int(k)) < 50}
        z = sum(dist.values()) or 1; dist = {k: p / z for k, p in dist.items()}
    d = int(_pick(dist, rng) or 2)
    if abs(d) >= 50:
        d = (1 if d > 0 else -1) * rng.randint(50, 500)
    return d


class Generator:
    """Holds the learned noise model and a country's vocabulary; produces families of synthetic pairs."""

    def __init__(self, model, vocab, seed=0, extra_abbrev=None):
        self.m, self.v = model, vocab
        self.rng = random.Random(seed)
        self.conf = {}
        for src in ("S2", "S3"):
            tab = {}
            for k, c in self.m["name"][src]["confusion"] + self.m["addr"][src]["confusion"]:
                if ">" in k and len(k) == 3:
                    tab.setdefault(k[0], []).append((k[2], c))
            ins = [(k[1], c) for k, c in self.m["name"][src]["confusion"] if k.startswith("+") and len(k) == 2]
            self.conf[src] = (tab, ins)
        ab = {}
        cnt = {(x, y): c for x, y, c in vocab.get("addr_abbrev", [])}
        for x, y, c in vocab.get("addr_abbrev", []):
            # frequent, alphabetic, clearly directional pairs only (drops accidental ones such as no <-> north)
            if c >= 100 and x.isalpha() and y.isalpha() and c >= 3 * cnt.get((y, x), 0):
                ab.setdefault(x, []).append((y, c))
        for x, y in (extra_abbrev or []):
            ab.setdefault(x, []).append((y, 20))
        self.abbr = ab
        self.swap_src = {}
        for x, y, c in vocab.get("swaps", []):
            self.swap_src.setdefault(x, []).append((y, c))
        # label-free split of mined added words by how often the pool record keeps the S1's house number:
        # decoy words come with a different house number (share >= 0.6), match-noise words about half the time
        # thresholds are per country (vocab["split"]): France matches almost never change the number (~1%), so its
        # decoy / match-noise cut-offs are much lower than US / India's; vocab["force_dec"] / ["force_match"] hold
        # words measured directly on the target country (optional)
        sp = vocab.get("split", {"dec": 0.6, "match": 0.55, "min_n": 30})
        diff = {w: (d / max(s + d, 1), s + d) for w, n, s, d in vocab["added"]}
        fdec, fmat = set(vocab.get("force_dec", [])), set(vocab.get("force_match", []))
        self.dec_words = [[w, n] for w, n, s, d in vocab["added"]
                          if w not in fmat and (w in fdec or diff[w][0] >= sp["dec"])]
        self.dec_words += [[w, 100] for w in fdec if w not in {x for x, _ in self.dec_words}]
        self.match_words = [[w, n] for w, n, s, d in vocab["added"] if w not in fdec and w not in fmat
                            and diff[w][0] <= sp["match"] and diff[w][1] >= sp["min_n"]]
        self.word_class = {w: ("decoy" if w in {x for x, _ in self.dec_words} else "match_noise"
                               if w in {x for x, _ in self.match_words} else "ambiguous") for w in diff}
        # optional country suffix operation for positives: [{"forms": [...], "p": per-positive probability}]
        self.suffixes = model.get("name_suffix", [])
        # legal suffixes: frequent trailing runs (>= 500 S1) whose tokens are not decoy-like (diff share <= 0.6)
        cand = {x for x in vocab.get("legal_tokens", []) if not (x in diff and diff[x][1] >= 50 and diff[x][0] > 0.6)}
        self.legal_runs = [r for r in vocab.get("legal_runs", []) if r[1] >= 500
                           and all(fold(x).strip(".,()") in cand for x in r[0].split())]
        self.legal = {fold(x).strip(".,()") for r in self.legal_runs for x in r[0].split()}
        self.dec_words = [x for x in self.dec_words if x[0] not in self.legal]
        bad = {w for w, _ in self.match_words} | fmat
        self.swap_src = {x: [(y, c) for y, c in v if y not in bad] for x, v in self.swap_src.items()}
        self.swap_src = {x: v for x, v in self.swap_src.items() if v}
        self.swap_targets = [[y, c] for x, y, c in vocab.get("swaps", []) if y not in bad]
        # other-script variants (label-free, script.py): latin word -> [[non-latin spelling, count]]
        self.script = vocab.get("script", {})
        self.p_script = vocab.get("script_p", {"name": 0.0, "addr": 0.0})

    # ---------------------------------------------------------------- token-level noise
    def typo(self, w, src):
        """Apply 1-2 learned character operations (substitution from the confusion table, insertion, deletion,
        transposition) to a word."""
        if len(w) < 3:
            return w
        st = self.m["name"][src]
        n = int(_pick(st["ops_per_typo"], self.rng) or 1)
        tab, ins = self.conf[src]
        for _ in range(max(1, min(n, 2))):
            op = _pick(st["char_ops"], self.rng) or "sub"
            i = self.rng.randrange(1, len(w)) if len(w) > 1 else 0
            if op == "sub":
                ch = w[i].lower()
                cands = tab.get(ch)
                new = self.rng.choices([c for c, _ in cands], [n_ for _, n_ in cands])[0] if cands else self.rng.choice(LETTERS)
                new = new.upper() if w[i].isupper() else new
                w = w[:i] + new + w[i + 1:]
            elif op == "ins":
                new = self.rng.choices([c for c, _ in ins], [n_ for _, n_ in ins])[0] if ins else self.rng.choice(LETTERS)
                w = w[:i] + (new.upper() if w[i - 1].isupper() else new) + w[i:]
            elif op == "del" and len(w) > 3:
                w = w[:i] + w[i + 1:]
            elif op == "transpose" and i < len(w) - 1:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w

    def abbrev(self, w):
        """Abbreviate a word: a mined abbreviation of it if one exists, else prefix truncation."""
        f = fold(w)
        if f in self.abbr:
            cands = self.abbr[f]
            y = self.rng.choices([c for c, _ in cands], [n for _, n in cands])[0]
            return y.upper() if w.isupper() else (y.capitalize() if w[:1].isupper() else y)
        if len(w) < 5 or self.rng.random() > 0.2:
            return w
        k = max(2, int(len(w) * self.rng.uniform(0.3, 0.5)))
        return w[:k] + ("." if self.rng.random() < 0.3 else "")

    def case(self, s, dist):
        """Re-case a whole string following a learned case-style distribution."""
        c = _pick(dist, self.rng)
        if c == "upper":
            return s.upper()
        if c == "lower":
            return s.lower()
        if c == "title":
            return " ".join(x[:1].upper() + x[1:].lower() if x else x for x in s.split(" "))
        return s

    # ---------------------------------------------------------------- name / address noise
    def noisy_name(self, name, src, k):
        """Match noise on a business name (k = domain-randomisation scale)."""
        st = self.m["name"][src]; pr = st["pair_rates"]; rng = self.rng
        if rng.random() < pr.get("web", 0) * k:
            core = [fold(x) for x in name.split() if fold(x).strip(".,()") not in self.legal]
            j = re.sub(r"[^a-z0-9']", "", "".join(core)) or "x"
            tpl = rng.choice(["{}.com", "@{}", "www.{}.com", "{}.com"])
            return tpl.format(j)
        w = name.split()
        # drop tokens (keep at least one)
        if len(w) > 1:
            keep = [x for x in w if rng.random() >= st["tok_drop_rate"] * k]
            w = keep if keep else [w[0]]
        # legal suffix change: drop / swap / add (learned added-word rate, filled with T's legal runs)
        runs = self.legal_runs
        p_add = (1 - st["n_added_words"].get("0", st["n_added_words"].get(0, 1))) * k
        if rng.random() < p_add:
            if runs and (rng.random() < 0.5 or not self.match_words):
                while w and fold(w[-1]).strip(".,()") in self.legal and len(w) > 1:
                    w = w[:-1]
                if rng.random() < 0.7:
                    w = w + _pick_w(runs, rng).split()
            elif self.match_words:
                x = _pick_w(self.match_words, rng); x = x.upper() if name.isupper() else x.capitalize()
                pos = _pick(self.m["decoy"]["add_pos"], rng)
                w = [x] + w if pos == "prefix" else w + [x] if pos == "suffix" or len(w) < 2 else w[:1] + [x] + w[1:]
        out = []
        for x in w:
            r = rng.random()
            if r < st["tok_typo_rate"] * k:
                x = self.typo(x, src)
            elif r < (st["tok_typo_rate"] + st["tok_abbrev_rate"]) * k:
                x = self.abbrev(x)
            out.append(x)
        w = out
        if len(w) > 1 and rng.random() < pr.get("reorder", 0) * k:
            i = rng.randrange(len(w) - 1); w[i], w[i + 1] = w[i + 1], w[i]
        if rng.random() < pr.get("dup_token", 0) * k:
            i = rng.randrange(len(w)); w.insert(i, w[i])
        # country suffix (e.g. "Pongiste Atelier SARL" -> "Pongiste SARL & Fils"): one core word usually dropped
        for sfx in self.suffixes:
            if rng.random() < sfx["p"] * k:
                core = [i for i, x in enumerate(w) if fold(x).strip(".,()&") not in self.legal]
                if len(core) > 1 and rng.random() < sfx.get("p_drop", 0.8):
                    w.pop(rng.choice(core[1:]))
                x = rng.choice(sfx["forms"])
                w = w + (x.upper().split() if name.isupper() else x.split())
                break
        s = " ".join(w)
        if st["alias_junk"] and rng.random() < pr.get("alias", 0) * k:
            s = f"{_pick_w(st['alias_junk'], rng).capitalize()} {_pick_w(st['alias_link'], rng)} {s}"
        if st["num_templates"] and rng.random() < 0.3 * k * sum(c for _, c in st["num_templates"]) / max(st["pairs"], 1):
            s = s + " " + _pick_w(st["num_templates"], rng, 1.0).replace("<N>", str(rng.randint(100, 99999)))
        if " " in s and rng.random() < pr.get("hyphen_join", 0) * k:
            i = [m.start() for m in re.finditer(" ", s)]; p = rng.choice(i); s = s[:p] + "-" + s[p + 1:]
        if " " in s and rng.random() < pr.get("double_space", 0) * k:
            i = [m.start() for m in re.finditer(" ", s)]; p = rng.choice(i); s = s[:p] + " " + s[p:]
        return self.case(s, st["case"])

    def noisy_hn(self, comp, ha, dist, delta, k):
        """Rewrite the house number (first digit run of the street component) following the learned mix."""
        if ha is None or not any(ch.isdigit() for ch in comp):
            return comp
        ev = _pick(dist, self.rng); r = self.rng
        if ev == "same" or ev is None:
            return comp
        if ev == "missing":
            t = comp.split()
            if t and re.fullmatch(r"#?\d+(-\d+)?[A-Za-z]?", t[0]) and len(t) > 1:
                return " ".join(t[1:])
            return comp
        if ev == "same_zero_pad":
            return edit_number(comp, lambda s: "0" * r.randint(1, 2) + s)
        if ev == "same_letter":
            return edit_number(comp, lambda s: s + r.choice("ABCD"))
        if ev == "same_prefixed":
            return edit_number(comp, lambda s: r.choice(["#", "# ", "No ", "No. "]) + s) if comp.split()[0][:1].isdigit() else comp
        if ev == "same_range":
            if re.search(r"\d+\s*[-/]\s*\d+", comp):
                return comp
            return edit_number(comp, lambda s: f"{s}-{int(s) + r.choice([2, 4, 6, 8])}")
        if ev == "truncated":
            return edit_number(comp, lambda s: (s[1:].lstrip("0") or s) if len(s) > 1 else s)
        if ev == "shifted" and delta:
            d = _delta(delta, r, big=False)
            return edit_number(comp, lambda s: str(max(1, int(s) + d)))
        return comp

    def noisy_addr(self, addr, src, k, hn_override=None, decoy=False):
        """Match noise on an address (component drop/reorder, house-number format, abbreviations, typos, junk,
        case). hn_override replaces the house number first (decoys, which use the decoy-learned address noise
        with the house-number shift events removed: the shift is the decoy operation itself)."""
        st = dict(self.m["addr"][src + "_decoy"] if decoy and (src + "_decoy") in self.m["addr"] else self.m["addr"][src])
        if decoy:        # the shift is the decoy operation itself: its mass goes to "same" (format kept)
            hn = {e: p for e, p in st["hn"].items() if e not in ("shifted", "truncated")}
            hn["same"] = hn.get("same", 0) + st["hn"].get("shifted", 0) + st["hn"].get("truncated", 0)
            st["hn"] = hn
        pr = st["pair_rates"]; rng = self.rng
        if rng.random() < pr.get("empty", 0) * k:
            return ""
        cs = split_addr(addr)
        ks = street_comp(cs)
        ha, _ = house_number(addr)
        if ks >= 0:
            if hn_override is not None and ha is not None:
                cs[ks] = edit_number(cs[ks], lambda s: str(hn_override)); ha = hn_override
            cs[ks] = self.noisy_hn(cs[ks], ha, st["hn"], st["hn_delta"], k)
        # drop components (never the street one)
        nd = _pick(st["ncomp_delta"], rng)
        nd = int(nd) if nd is not None else 0
        if nd < 0 and rng.random() < k:
            for _ in range(-nd):
                other = [i for i in range(len(cs)) if i != ks]
                if other and len(cs) > 1:
                    i = rng.choice(other); cs.pop(i); ks = ks - 1 if (ks > i) else ks
        # component swap / add with T's own address components (cities, regions), at the learned rates
        comps = self.v.get("components", [])
        if comps:
            other = [i for i in range(len(cs)) if i != ks]
            if other and rng.random() < pr.get("comp_swap", 0) * k:
                cs[rng.choice(other)] = _pick_w(comps, rng)
            elif rng.random() < pr.get("comp_add", 0) * k:
                cs.insert(rng.randrange(len(cs) + 1), _pick_w(comps, rng))
        # junk component
        junk = [x for x in st["junk_components"] if re.search(r"[A-Za-z]", x[0].replace("<N>", ""))]
        jr = sum(c for _, c in junk) / max(st["pairs"], 1)
        if junk and rng.random() < jr * k:
            j = _pick_w(junk, rng, 1.0)
            cs.insert(min(len(cs), (ks + 1) if ks >= 0 else len(cs)), re.sub("<N>", lambda _: str(rng.randint(1, 9999)), j))
        # word-level abbreviations / typos
        out = []
        for c in cs:
            w = c.split()
            for i, x in enumerate(w):
                if any(ch.isdigit() for ch in x):
                    continue
                r = rng.random()
                if fold(x) in self.abbr and r < 0.5 * k:
                    w[i] = self.abbrev(x)
                elif r < st["tok_typo_rate"] * k:
                    w[i] = self.typo(x, src)
                elif r < (st["tok_typo_rate"] + 0.01) * k:
                    w[i] = self.abbrev(x)
            out.append(" ".join(w))
        cs = out
        if len(cs) > 1 and rng.random() < pr.get("comp_reorder", 0) * k:
            rng.shuffle(cs)
        return self.case(", ".join(cs), st["case"])

    # ---------------------------------------------------------------- decoy operations
    def decoy_core(self, name, addr, others):
        """Apply one learned decoy-operation combination with T's vocabulary. Returns (name, addr, hn, op)."""
        rng = self.rng; d = self.m["decoy"]
        combo = _pick(d["combos"], rng) or "name_add"
        addr0 = addr
        ops = combo.split("+")
        w = name.split()
        hn = None
        if "name_other" in ops:
            core = [x for x in w if fold(x).strip(".,()") not in self.legal and len(x) > 2]
            for _ in range(5):
                w = rng.choice(others).split()
                if fold(" ".join(w)) != fold(name):
                    break
            if core and rng.random() < 0.6:      # real "different business" decoys usually keep one S1 word
                w.insert(rng.randrange(len(w) + 1), rng.choice(core))
        if "name_add" in ops or ("none" in ops and rng.random() < 0.5):
            n = int(_pick(d["n_add"], rng) or 1)
            for _ in range(max(1, min(n, 2))):
                word = _pick_w(self.dec_words, rng)
                if not word:
                    break
                word = word.upper() if name.isupper() else word.capitalize()
                pos = _pick(d["add_pos"], rng) or "suffix"
                core_end = len(w)
                while core_end > 1 and fold(w[core_end - 1]).strip(".,()") in self.legal:
                    core_end -= 1
                if pos == "prefix":
                    w.insert(0, word)
                elif pos == "middle" and core_end > 1:
                    w.insert(rng.randrange(1, core_end), word)
                else:
                    w.insert(core_end, word)
        if "name_swap" in ops and w:
            pref = [i for i, x in enumerate(w) if fold(x).strip(".,()") in self.swap_src]
            idx = [i for i, x in enumerate(w) if fold(x).strip(".,()") not in self.legal] or list(range(len(w)))
            i = rng.choice(pref) if pref and rng.random() < 0.7 else rng.choice(idx)
            src = fold(w[i]).strip(".,()")
            y = None
            if src in self.swap_src and rng.random() < 0.7:
                c = self.swap_src[src]; y = rng.choices([a for a, _ in c], [b for _, b in c])[0]
            if y is None:
                y = _pick_w(self.swap_targets, rng) or _pick_w(self.dec_words, rng)
            w[i] = y.upper() if w[i].isupper() else y.capitalize()
        if "name_drop" in ops and len(w) > 1:
            w.pop(rng.randrange(len(w)))
        cs = split_addr(addr); ks = street_comp(cs)
        if "hn_shift" in ops:
            ha, _ = house_number(addr)
            if ha is not None:
                delta = _delta(d["hn_delta"], rng, big=True)
                hn = max(1, ha + (delta if delta != 0 else 2))
        if "street_diff" in ops and ks >= 0 and self.v["streets"]:
            t = cs[ks].split()
            num = t[0] if t and any(ch.isdigit() for ch in t[0]) else ""
            cs[ks] = (num + " " if num else "") + rng.choice(self.v["streets"])
            addr = ", ".join(cs)
        if "none" in ops and "name_add" not in ops:
            runs = self.legal_runs
            if runs:
                while len(w) > 1 and fold(w[-1]).strip(".,()") in self.legal:
                    w = w[:-1]
                w = w + _pick_w(runs, rng).split()
        if fold(" ".join(w)) == fold(name) and hn is None and fold(addr) == fold(addr0):
            ha, _ = house_number(addr)      # never emit a "decoy" identical to its S1: force a house-number up-shift
            hn = (ha + _delta(d["hn_delta"], rng, big=True) if ha is not None else None)
            if hn is not None and hn == ha:
                hn = ha + 2
            if hn is None:
                w = w + [_pick_w(self.dec_words, rng) or "x"]
            combo = combo + "+forced"
        return " ".join(w), addr, hn, combo

    def to_script(self, s):
        """Write the words of s that have a mined other-script spelling in that script (each with prob 0.9)."""
        def rep(m):
            w = m.group(0); f = fold(w)
            if f in self.script and self.rng.random() < 0.9:
                c = self.script[f]
                return self.rng.choices([x for x, _ in c], [n for _, n in c])[0]
            return w
        return re.sub(r"[^\W\d_]+", rep, s)

    def maybe_script(self, name, addr):
        """Apply the other-script operation to the name / address at the mined record-level rates."""
        if self.script:
            if self.rng.random() < self.p_script.get("name", 0):
                name = self.to_script(name)
            if self.rng.random() < self.p_script.get("addr", 0):
                addr = self.to_script(addr)
        return name, addr

    # ---------------------------------------------------------------- families
    def family(self, s1_name, s1_addr, n_pos, n_dec, others, p_s2):
        """Synthetic family of one S1: n_pos positives and n_dec decoys, each with its own U(0.5,1.5) scale."""
        rows = []
        for _ in range(n_pos):
            k = self.rng.uniform(0.5, 1.5); src = "S2" if self.rng.random() < p_s2 else "S3"
            nm, ad = self.maybe_script(self.noisy_name(s1_name, src, k), self.noisy_addr(s1_addr, src, k))
            rows.append((nm, ad, 1, "pos_" + src))
        for _ in range(n_dec):
            k = self.rng.uniform(0.5, 1.5); src = "S2" if self.rng.random() < p_s2 else "S3"
            nm, ad, hn, combo = self.decoy_core(s1_name, s1_addr, others)
            nm2, ad2 = self.maybe_script(self.noisy_name(nm, src, k * 0.5), self.noisy_addr(ad, src, k, hn_override=hn, decoy=True))
            rows.append((nm2, ad2, 0, "dec_" + combo))
        return rows
