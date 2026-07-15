"""Hand-written French dictionary, from GENERAL KNOWLEDGE ONLY.

Written on 26 Sep 2026 BEFORE any automatic mining was run on French records, and never edited after seeing mined
output or test records. Nothing here comes from the competition data.

Use: MATCH-NOISE vocabulary only (abbreviation <-> expansion, legal-form spelling variants), i.e. ways the SAME
entity can be written. It is never used to label decoys or to choose decoy words.
"""

# French company legal forms (all equivalent spellings of the same legal-form slot)
LEGAL_FORMS = ["SARL", "SAS", "SASU", "EURL", "EI", "SA", "SCI", "SNC", "SCOP", "SCA", "SCS", "SEL", "SELARL", "GIE", "EIRL",
               "Micro-entreprise", "Association"]
LEGAL_FORM_VARIANTS = {"SARL": ["S.A.R.L.", "Sarl", "sarl"], "SAS": ["S.A.S.", "Sas"], "SASU": ["S.A.S.U.", "Sasu"],
                       "EURL": ["E.U.R.L.", "Eurl"], "SA": ["S.A."], "SCI": ["S.C.I."], "SNC": ["S.N.C."], "EI": ["E.I."]}

# street types: full form -> common abbreviations
STREET_TYPES = {
    "rue": ["r", "r."],
    "avenue": ["av", "av.", "ave"],
    "boulevard": ["bd", "bd.", "boul", "blvd"],
    "place": ["pl", "pl."],
    "chemin": ["chem", "ch", "ch."],
    "impasse": ["imp", "imp."],
    "allee": ["all", "all."],
    "allée": ["all", "all."],
    "route": ["rte", "rte."],
    "faubourg": ["fbg", "fg"],
    "quai": ["qu", "qu."],
    "cours": ["crs"],
    "square": ["sq", "sq."],
    "passage": ["pass", "psge"],
    "residence": ["res", "rés"],
    "résidence": ["res", "rés"],
    "lotissement": ["lot"],
    "promenade": ["prom"],
    "rond-point": ["rpt"],
    "hameau": ["ham"],
    "sentier": ["sent"],
    "zone industrielle": ["zi", "z.i."],
    "zone artisanale": ["za", "z.a."],
    "centre commercial": ["cc", "c.cial"],
}

# saint / sainte forms
SAINT = {"saint": ["st", "st."], "sainte": ["ste", "ste."]}

# house-number suffixes and postal words
NUMBER_SUFFIXES = ["bis", "ter", "quater", "b", "t"]
POSTAL_WORDS = {"cedex": ["cedex", "CEDEX"], "boite postale": ["bp", "b.p."]}

# common titles and particles in French names/addresses (abbreviation pairs)
TITLES = {"general": ["gal", "gén", "gen"], "marechal": ["mal", "mar"], "maréchal": ["mal", "mar"], "docteur": ["dr"],
          "professeur": ["pr", "prof"], "president": ["pdt", "pres"], "président": ["pdt", "prés"], "commandant": ["cdt"],
          "capitaine": ["cne", "cap"], "colonel": ["col"], "lieutenant": ["lt"], "monseigneur": ["mgr"],
          "notre-dame": ["nd", "n.-d."], "etablissements": ["ets", "éts"], "établissements": ["ets", "éts"],
          "compagnie": ["cie"], "societe": ["ste", "sté"], "société": ["sté"], "freres": ["frs"], "frères": ["frs"]}


def abbreviation_pairs():
    """All (full, abbreviation) pairs above, lower-cased: MATCH noise for the generator."""
    pairs = []
    for d in (STREET_TYPES, SAINT, TITLES, POSTAL_WORDS):
        for full, abbrs in d.items():
            pairs += [(full.lower(), a.lower()) for a in abbrs]
    for form, vs in LEGAL_FORM_VARIANTS.items():
        pairs += [(form.lower(), v.lower()) for v in vs]
    return sorted(set(pairs))
