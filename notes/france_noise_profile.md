# France noise profile (for the synthetic-generator chat)

Source: label-free test analysis, 27 Sep. Kernels `sh-frsig`, `sh-words`, `sh-fils`, `sh-hn`; details in
`reports/structure_report.md` §5–§7. Base file: `dec_cebase_frv2_frce_fr93`. "Confident" = claimed by that file and
stage-2 p ≥ 0.998.

## House numbers
- True matches almost never perturb the house number. Among confident France pairs the change rate is **0.9%**
  (15.2k pairs with exactly one added word: 1.0%). US is 9.8% and India 20.7% on the same measure. Bias check: train
  true matches change 12.4% (US) and 23.7% (India), about 1.2× the confident rate, so the France true rate is ≈ 1.1%.
  Claimed France pairs in [0.93, 0.998) change 7–11%, so most of those are decoys.
- Decoys DO shift the number. Records adding a classic decoy word change it 49–64% of the time (see below).
- Generator implication for France: house-number noise ≈ 1% on matches (US ~10%, India ~20%). Formatting noise
  remains: "N°", "(52)", zero-padding "0143", "BIS/TER", reordering.

## Name noise: suffixes the generator adds to TRUE matches
Usual form: one S1 word (often the category word) is dropped and a suffix is added, e.g.
"Pongiste Atelier SARL" → "Pongiste SARL & Fils". US does the same with center/services/partners.

| Added word | Per France S1 | House number changed | Currently claimed |
|---|---|---|---|
| fils ("& Fils", "Et Fils") | 0.039 | 0.27% | 0% |
| cie ("& Cie") | 0.034 | ~1% (confident) | 85% |
| services | 0.034 | ~1% (confident) | 85% |
| groupe | 0.017 | 0.22% | 2% |
| developpement | 0.016 | 0.28% | 0% |
| associes ("& Associés") | 0.015 | 0.13% | 0% |
| frs (Frères) | 0.0035 | – | 94% |

- Total ≈ 0.17 per S1 (US noise suffixes ≈ 0.29 per S1, India ≈ 0.23).
- US suffixes are essentially absent in France: center 0.0007 per S1, partners 0, incorporated 0.
- Legal-form swaps (SARL / SAS / SASU / SA / EURL / SCI / EI) and "(France)" inside parentheses also appear on matches.

## Decoy words: added word + shifted house number

| Added word | House number changed | Claimed |
|---|---|---|
| centre | 64% | 27% |
| service (singular) | 62% | 31% |
| federation | 56% | 14% |
| compagnie | 49% | 44% |
| distribution | – (same-number share 9%) | 0% |

## Ambiguous (keep the number, rarely claimed; the label-free tests cannot decide)
france (3.9% changed), club (4.9%), ecole (0.7%), amicale, comite, amis, parents, union, primaire, loisirs, sportive,
fetes, college, lycee, maison. "+india" is a pure decoy in train (P = 0.00), so treat "+france" as a decoy by analogy.

## Address noise (French)
- Street-type abbreviations: Rue → R / R. ; Boulevard → BD / Bd. ; Avenue → AV / Av. / AVE ; Allée → ALL / All. ;
  Impasse → IMP. ; Promenade → PROM.
- Uppercasing; accent drops; letter typos (GUSTAE, TLLEUL, Mimoaas, BOULEOARD, Jen for Jean).
- Region ↔ département swaps (Nouvelle-Aquitaine ↔ Gironde, Hauts-de-France ↔ Nord / Pas-de-Calais,
  Pays de la Loire ↔ Loire-Atlantique); region dropped.
- Component reordering; the address is sometimes empty (≈ 2.6% of test pool records overall).
- Among claimed France pairs, 57% have address token_sort similarity < 80 (US 25%, India 30%).

## Counts (France vs the train generator)
- Pool records per S1: France 5.53 (S2 2.71 + S3 2.82). Test US 5.76, India 5.82. Train 4.68.
- Best file predicts 3.08 matches per France S1 (US 3.38, India 3.34; train generator 3.46) and 6.6% empty
  (train P(no match) 5.6%).
