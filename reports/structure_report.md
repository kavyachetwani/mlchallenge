# Structure hunt (27 Sep): what could explain the 0.983 → 0.990+ LB gap

Kernels (CPU, no test labels, no hand labels): `kavyachetwani/sh-struct` (steps 2–4), `kavyachetwani/sh-overlap`
(train↔test entity overlap A–E), `kavyachetwani/sh-orphan` (step 5, France recall, surplus pool records).
Probe used as a stand-in for test labels: `matching_results_dec_cebase_frv2_frce_fr93.tsv` (+ `candidate_pairs_dec_frv2.tsv`).

## 1. Scoring: candidates are not scored

- problem.md: matching_results.tsv "is the only file scored on the leaderboard"; candidate_pairs.tsv "is not scored
  on the leaderboard; we use it to analyse blocking quality". videoppt.txt: candidates are "used to audit the quality
  of your blocking".
- Metric: macro F0.5 per S1 over all S1. Singletons count (1.0 when predicted empty, else 0). No per-country weighting,
  no candidate cap, no separate singleton metric. The public LB is an unspecified subset of test.
- validate_submission.py: format only (header, duplicate rows, duplicate ids in a list, S1 self-matches, S2/S3 prefix,
  every S1 present, no extra S1). It only *warns* if a match is not a candidate. The id-existence check is optional
  ("only lowers your score"). It never computes a score.
- **LB impact: 0.** The gap is not in scoring.

## 2. Columns: nothing hidden

- Every TSV has exactly `entity_id, business_name, business_address, country`: 3 tabs on every row, no BOM, no CRLF,
  no stray whitespace. The ground truth has 2 columns.
- The only nulls are empty addresses in S2/S3 (train 3.3%, test 2.6%). Country values: train {US, India};
  test {India 810k, US 663k, France 259k}.
- Our pipeline already uses all four columns. **LB impact: 0.**

## 3. IDs and row order: no signal (fully shuffled, random ids)

- IDs: `S{k}-<random integer in [1, 1e9)>`, not sorted, no gaps pattern. Spearman(id, row) < 6e-4 in every file. No id
  is shared between train and test.
- Train true pairs: Spearman(S1 row, match row) 0.001 / −0.0007 (S2 / S3); Spearman(S1 id, match id) about 1e-4.
  Median |relative position difference| 0.293, shuffled 0.293.
- An S1's matches are not contiguous: median row span 2.0M (random ≈ 1.7M). The next row is the same S1's match with
  rate 2.7e-7.
- Decoys don't sit next to their parent: name similarity of the unmatched next-row record to the parent S1 is 31.3,
  against 31.3 for a random S1.
- Test (our predictions as stand-in labels) behaves identically in every country.
- **No leak to report. LB impact: 0.**

## 4. Generator counts: country-invariant generator; test pool has +1.0 record per S1

| Train | US | India |
|---|---|---|
| P(no match) | 0.0558 | 0.0559 |
| mean S2 matches / S1 | 1.672 | 1.676 |
| mean S3 matches / S1 | 1.787 | 1.788 |
| decoys / S1 / source | 0.607 | 0.608 |
| matched share of pool | 0.734 / 0.746 | 0.734 / 0.747 |

- The joint (k2, k3) histogram agrees to within 0.001. The top cells are (1,1) 12.2%, (1,2) 11.4%, (2,1) 10.1%,
  (2,2) 9.4%, (0,0) 5.6%.
- Each pool record belongs to at most one S1. There are no cross-country pairs. Every S1 is in the ground truth.

| Test | S2+S3 records / S1 | Predicted matches / S1 (probe) | Predicted empty |
|---|---|---|---|
| train (reference) | 4.68 | 3.46 (true) | 5.6% (true) |
| US | 5.76 | 3.38 | 5.8% |
| India | 5.82 | 3.34 | 5.9% |
| France | 5.53 | 3.08 | 6.6% |

- The test pool carries about 1.0 extra record per S1 in every country. Those records are **not** extra matches: our
  US/India predictions already sit at 97–98% of the generator's 3.46.
- So the surplus is either denser decoys or records whose S1 is absent from test S1. The latter would mean about 21%
  more S1 entities than test S1 holds. See `sh-overlap` / `sh-orphan`.
- **France deficit:** under the invariant generator, France should have about 3.46 true matches per S1, like US and
  India. We predict 3.08: about 0.28 fewer per S1 than the US/India level (−9% recall) and about 0.8 pt more empty rows.
  Estimated cost (see §5): wrongly empty France S1s ≈ 0.8% × 259k ≈ 2k S1 × 1.0 ≈ −0.0012 LB. The recall shortfall on
  non-empty France S1s: 8% missing recall at precision 1 gives F0.5 ≈ 0.983 per S1, i.e. about −0.017 × 15% ≈
  −0.0026 LB. A perfect France recall fix is therefore worth only about +0.003–0.004 LB. France's larger loss is
  precision (implied France F0.5 ≈ 0.92).

<!-- sections 5 / A–E appended when sh-orphan / sh-overlap land -->

## Train↔test entity overlap ("training-set entity lookup"), `sh-overlap`: no overlap, lead rejected

Normalisation: NFKD, strip marks, lowercase, non-alphanumerics → space, then sort tokens (order-invariant).
Near-duplicate tiers are searched within blocks of (house number or first address word) × first name token, block
product ≤ 400. Strict: ratio ≥ 95 on sorted name AND sorted address. Loose: name token_set ≥ 95 AND address ≥ 90.

| | Test records | Exact twin | Strict near twin | Loose |
|---|---|---|---|---|
| **A** test S1 vs train S1 | 1,732,544 | **0** | **0** (472k S1 searched) | 19 |
| **B** test pool vs train pool | 9,969,589 | 9,989 | 237 | 9,938 |

- A per country: US 0%, India 0%, France 0%. The exact join is global (not blocked), so the absence of S1 overlap is
  certain for identical text. The strict search found nothing in the 27% of S1 it could reach.
- B per country (exact + strict): US 0.18%, India 0.07%, France 0.001%. 98% of those twins are train matches, not
  decoys. They look like chance collisions of generic records, not shared entities.
- C: none of those twins' train S1 has a test twin. All 10,042 records are "out-of-test entities". Our best file
  assigns 629 of them to a test S1 (US 444, India 184, France 1).
- D: there are no S1s with a train twin, so there is nothing to transfer.
- E: (i) dropping those 629 pairs is worth ≤ +0.00009 LB (upper bound: every pair a false positive). (ii) Label
  transfer is worth 0.
- **Verdict: no train↔test entity overlap. No post-processor built.** The top teams' ~0.998 US/India cannot come
  from a train lookup.

## 5. France recall decomposition (`sh-orphan`): the France excess sits in low-similarity candidates

Every test pool record is classified against our best file (claimed) and its candidate lists (`candidate_pairs_dec_frv2`,
4.13 candidates per S1). "Similar" means name token_set ≥ 90 AND address token_sort ≥ 80 to the best candidate S1.

| Records / S1 | Claimed | Candidate, similar (under-scored?) | Candidate, low similarity | In no candidate list | Total pool |
|---|---|---|---|---|---|
| US | 3.38 | 0.18 | 0.25 | 1.95 | 5.76 |
| India | 3.34 | 0.08 | 0.26 | 2.14 | 5.82 |
| **France** | **3.08** | **0.08** | **0.64** | **1.73** | 5.53 |

- There is no France excess of similar-but-unclaimed candidates (0.08, the same as India), so "under-scored by stage 2"
  is not France's problem on this measure.
- France has +0.39 low-similarity unclaimed candidates per S1 over US/India. This is about the size of its match deficit
  (0.38 against the generator's 3.46; 0.28 against the US/India level). **Hypothesis:** French true matches whose text
  is heavily transformed (abbreviations, accents, word swaps) are missed by both our model and plain string
  similarity. Under test in `sh-frlo`.
- Records in no candidate list: a block search finds a plausible test-S1 parent for 21% / 8% / 3% (US / India /
  France). The search recovers only 49% / 29% / 28% of claimed pairs, so corrected ≈ 43% / 28% / 12%. These are
  mostly generated near-duplicate decoys, not blocking misses. France has the fewest.
- A plausible train-S1 parent was found for ~0% of these records in every country (US 0.01%). This independently
  confirms no train↔test overlap. The test surplus (+1.0 record/S1) is therefore records of entities that are not in
  any S1 we see, plus denser decoys. Neither is recoverable.

### 5b. Breakdown of the France low-similarity excess (`sh-frlo`)

| Unclaimed low-similarity candidates / S1 | US | India | France |
|---|---|---|---|
| name ≥ 90, address < 80 | 0.148 | 0.093 | **0.274** |
| name < 90, address ≥ 80 | 0.061 | 0.085 | **0.145** |
| both low | 0.041 | 0.086 | **0.219** |
| Claimed pairs with address sim < 80 (reference) | 25% | 30% | **57%** |

- French addresses are rewritten heavily even inside accepted matches: street-type abbreviations (R., BD, AV., ALL,
  IMP.), "N°", zero-padding, region vs département, uppercase, and letter typos. The "similar" cut-off used in §5 is
  therefore too strict for France, and part of France's "low-similarity" excess is simply that.
- Patterns in the samples (not labelled, for rule discovery only):
  1. Same street and the same house number. The name keeps its head word, a category word is dropped, and a family
     suffix is added. Examples: "Pongiste Atelier SARL" → "Pongiste SARL & Fils"; "Calais Centre EURL" →
     "Calais EURL & Fils"; "Quille Sport EURL" → "Quille EURL Et Fils". This does not fit the decoy signature seen in
     train (an added word plus a house number shifted upward).
  2. The same name (only the legal form changes) with an empty address.
  3. The same name with a house number shifted by 1–5: the train decoy signature; correctly left unclaimed.
- The claimed/unclaimed split of these shapes is quantified with train-label shape probabilities in `sh-frsig`.

### 5c. Train-label shape probabilities applied to test (`sh-frsig`)

Each pool record's best S1 partner gets a shape: house number same / different / missing × address-similarity bucket
× name words dropped / added (legal forms and function words removed). P(match | shape) is fitted on train (US+India,
4.6M best pairs, 3.49M positive).

| Per S1 | US | India | France |
|---|---|---|---|
| Unclaimed best-candidate records | 0.43 | 0.34 | **0.72** |
| Expected true matches among them | 0.085 | 0.124 | **0.329** |
| … with shape P ≥ 0.8 | 0.065 | 0.103 | **0.291** |
| One-word swaps (unclaimed) | 0.046 | 0.067 | **0.249** |
| One-word swaps (claimed) | 0.338 | 0.259 | 0.124 |

- France hides about 0.21–0.25 more matches per S1 than US/India. This agrees with the step-4 deficit (0.28), which
  was derived independently.
- The absolute shape probabilities are only a rough prior (for US claimed pairs they imply precision 0.94, against a
  validated ≈ 0.99). Only the cross-country difference is used.
- **Train: the swapped-in word decides.** Generator noise suffixes are matches: center 0.99 (80k), services 0.98 (58k),
  service 0.99, partners 0.98. Real content words are decoys: solutions 0.00, india 0.00, industries 0.00,
  developers 0.00, foundation 0.00, marketing 0.00, global 0.00.
- **France:**
  - Claimed swaps add cie, services, compagnie, frs, i.e. accepted as noise.
  - The unclaimed swaps add **fils 8.5k, france 4.8k, groupe 3.7k, associes 3.5k, developpement 3.2k**, club 2.9k,
    centre 2.7k, comite 2.1k, compagnie 1.9k, amis 1.5k, ecole 1.4k, federation 1.3k.
  - Dropped words: club, ecole, comite, amicale, amis, sportive, centre, france, college, union.
  - "fils / associes / groupe / developpement" look like the French generator's suffix noise (the analogue of
    "& Partners", "Services"). "france" is the analogue of "+india" (a decoy).
- Discriminator (`sh-words`): decoys shift the house number (same number in 10% of decoys, against 79% of matches).
  For each added word: its same-house-number share, validated against P(match) on train.

### 5d. Added word × house number on test (`sh-words`)

The train pairs are blocked on house number, so there the same-number share is 1 by construction. What train does
show is that decoy words are decoys even at the same number: public, holdings, enterprises, group, industries, exports,
ventures, overseas, solutions, foods, trading and engineering all have P(match) = 0.00. Noise words are ~0.99: center,
services, partners, incorporated, honorifics (smt, dr, mr, sri, shri), OCR forms (5ervices, lnc, hea1th).

On test (candidates from our blocker, no house-number constraint), words whose status train fixes validate the reading:

| Word (train P) | Country | Same house number | Address sim ≥ 70 | Claimed |
|---|---|---|---|---|
| center / services (0.99) | US | 0.85 | 0.92 | 0.97–0.98 |
| center / services (0.99) | India | 0.70–0.74 | 0.80 | 0.89–0.97 |
| enterprises (0.00) | India | 0.29 | 0.34 | 0.00 |
| business (–) | India | 0.34 | 0.69 | 0.00 |

France splits into three groups:

| France added words | Same house number | Claimed | Reading |
|---|---|---|---|
| services, cie, frs, st, r, 5arl | 0.89–0.96 | 0.87–0.98 | noise; accepted (correct) |
| centre, compagnie, federation, service, distribution | 0.09–0.51 | 0.00–0.43 | classic shifted-number decoys; rejected (correct) |
| **fils, groupe, developpement, associes** (9.6k / 4.1k / 3.9k / 3.8k) | **1.00** | 0.00–0.02 | ? |
| france, club, ecole, amicale, parents, union, primaire, loisirs, pharmacie… | 0.87–1.00 | ≈ 0 | ? |

- The last two groups keep the house number more often than true matches do (true matches get number noise 5–13% of
  the time). That points to a separate generator mechanism, "a different business that happens to share an address"
  (videoppt.txt). It is a France-only decoy type that is absent from train, where shifted-number decoys dominate.
- If so, our rejection is correct and the France "deficit" in §4 is a generator difference, not missed recall.
- Decisive label-free test: the claimed-count deficit of the S1s these records attach to (`sh-cnt`).

### 5e. Count test (`sh-cnt`): inconclusive. SUPERSEDED by §6: the house-number argument below used the wrong baseline

Mean claimed matches of the S1 that a record is best-paired to (test), against train calibration (true k):

| Group | Train (true k) | Test US / India | Test France |
|---|---|---|---|
| Base (all S1) | 3.46 | 3.38 / 3.34 | 3.08 |
| S1 owning a matched noise-word record (center, services, partners) | 4.27–4.31 | 4.19–4.23 (claimed) | cie / services / frs claimed: 3.91–3.96 |
| S1 with a decoy (group, holdings, enterprises…) | 3.16–3.55 (≈ base − 0.15) | enterprises / business / foundation unclaimed (India): 3.41–3.69 | centre / compagnie / federation unclaimed: 3.06–3.11 |
| **S1 with an unclaimed fils / groupe / developpement / associes / france record** | – | – | **2.96–2.99** |

- Match hypothesis: 3.96 − 1 ≈ 2.96. Decoy hypothesis: base − 0.15 ≈ 2.93 (train analogue) or ≈ 3.1 (France classic
  decoys). **The count test cannot separate them.**
- House-number exactness can. Claimed France noise-word matches have the number perturbed 5–11% of the time (cie 0.92,
  services 0.89, frs 0.95). The fils group has 0 / 9,647 perturbed (groupe 0 / 4.1k, developpement 0 / 3.9k,
  associes 0 / 3.8k). One match mechanism cannot produce both rates. This points to a France-only "different business
  at the same address" decoy mechanism, and our current rejection is then correct.
- Decision value: flipping the ≈ 21k S1 that have such a record is worth ≈ +0.0007 LB if they are matches (F 0.94 → 1
  on ≈ 1.2% of S1) and ≈ −0.0025 if they are decoys (F 1 → ≈ 0.8). Adding them pays only if P(match) > ≈ 0.78, and the
  evidence says the opposite. **Not recommended**, except possibly as a single "fils only" LB probe (≈ 9.4k S1,
  ±0.0003 / −0.001).

## Summary and LB-impact table

| Hypothesis | Finding | Estimated LB impact |
|---|---|---|
| Candidates / scoring structure | Not scored; plain macro F0.5; no weighting | 0 |
| Hidden columns | None; 4 columns everywhere | 0 |
| ID / row-order leak | None; random ids, shuffled files (\|Spearman\| < 1e-3) | 0 |
| Train↔test entity overlap | S1: 0 exact / 0 strict of 1.73M; pool: 0.10% chance collisions | ≤ +0.0001 (drop 629 pairs) |
| Surplus test pool (+1.0 rec/S1) | Not matches; not train entities; unclaimable records + denser decoys | 0 (explains precision pressure only) |
| France match deficit (0.28/S1) | Mostly one-word swaps at the same house number. Per §6, fils / groupe / developpement / associes are French noise suffixes (matches) that we reject; france / club / ecole stay ambiguous | ≈ +0.0007 (P-FILS-A2) |
| France predicted-empty excess (6.6% vs 5.6–5.9%) | ≈ 2k S1 | ≤ +0.001 (if all were real matched S1) |

**Bottom line:** the provided data has no hidden structure, leak or train-overlap that can explain a 0.007 gap. Every
structural lever found here is worth ≤ 0.002 LB. The biggest one is the French noise suffixes (≈ +0.0007, §6),
which the model rejects because they are unseen words. The remaining gap must come from modelling: pair-level precision on US/India (validation 0.989 against an
oracle of ≈ 0.995) and France precision (implied F0.5 ≈ 0.92).

## 6. Follow-up (`sh-fils`): the decisive check reverses §5d/§5e. French suffix records ARE matches

**Correction.** §5d/§5e compared "fils" against US/India house-number change rates. France's own confident matches
(claimed by the best file AND stage-2 p ≥ 0.998, i.e. the CE is bypassed and blend = p) almost never change the
number:

| Confident matches | Pairs | House number changed |
|---|---|---|
| France (all) | 693k | **0.9%** |
| France, only one added word | 15.2k | 1.0% (cie 1.0%, services 1.0%) |
| US | 1.89M | 9.8% |
| India | 2.14M | 20.7% |

- All France best pairs by added word, house number changed: **fils 0.27%, groupe 0.22%, developpement 0.28%,
  associes 0.13%** (the France match profile). Classic France decoys: centre 64%, service 62%, federation 56%,
  compagnie 49%.
- (a) US/India noise suffixes in France: center 0.0007 per S1, partners 0, incorporated 0. Only "services" occurs
  (0.034 per S1, 85% claimed). France has its own suffix list.
- (b) Per-S1 rate of added words:

  | France | Per S1 | US | Per S1 |
  |---|---|---|---|
  | fils | 0.039 | center | 0.100 |
  | cie | 0.034 | services | 0.074 |
  | services | 0.034 | partners | 0.041 |
  | groupe | 0.017 | service | 0.036 |
  | developpement | 0.016 | incorporated | 0.031 |
  | associes | 0.015 | | |
  | **Total** | **≈ 0.17** | **Total (US) / India** | **≈ 0.29 / 0.23** |

  In both countries the dominant form is "one S1 word dropped + suffix added" (US center: 0.084 of 0.100).
- **Conclusion: French noise suffixes = matches.** fils, groupe, developpement and associes are claimed 0–2%, while
  their siblings cie, services and frs are claimed 85–94%.
- "france", "club", "ecole" also keep the house number (3.9%, 4.9%, 0.7% changed) with 0–6% claimed. That is
  ambiguous. "+india" is a pure decoy in train (P = 0.00), so "france" stays out.

### Probe files (official validator PASS, NOT submitted; base = `dec_cebase_frv2_frce_fr93`)

| File | France S1 changed | Pairs added | France empty before → after | Content |
|---|---|---|---|---|
| P-DIAG | 0 (all US/India rows emptied: 1.39M S1, 4.95M pairs removed) | 0 | 6.60% → 6.60% | France-only diagnostic |
| P-FILS-A | 3,092 | 3,200 | 6.60% → 6.57% | fils 1469, developpement 792, groupe 510, associes 423 (core name intact) |
| **P-FILS-A2** | 20,112 | 21,270 | 6.60% → 6.36% (614 S1 were empty) | fils 9600, groupe 4040, developpement 3885, associes 3745 (≤ 1 S1 word dropped) |
| P-FILS-B | 38,615 | 42,991 | 6.60% → 5.87% | fils 7036, france 3684, groupe 3063, associes 2873, developpement 2684, club 2338, comite 1500, ecole 1146, amis, amicale, … |

- Exclusivity: a record is added only if no S1 claims it, and only to its best candidate S1. US/India rows are
  unchanged in every FILS file.
- P-DIAG readout: France F0.5 ≈ (LB − 0.0558 × 0.8502) / 0.1498 = (LB − 0.0474) / 0.1498. This assumes the public
  subset has the full-test country mix; the emptied US/India rows score 1 only on their ≈ 5.58% singletons.
- Expected effect if the suffix records are matches (each gains ≈ +0.06 F0.5, from recall 3/4 to 1):
  A ≈ +0.0001, **A2 ≈ +0.0007** (20.1k France S1 × ≈ +0.06 / 1.73M). B adds ≈ 21k ambiguous france/club/ecole/comite records; if those are decoys they
  cost ≈ −0.2 each, so B risks ≈ −0.002.

Files are in `runs/sh-fils/v1/` (P_DIAG.tsv, P_FILS_A.tsv, P_FILS_A2.tsv, P_FILS_B.tsv). The kernel ran the validator on each file against test_source1: all PASS. US/India rows are identical to the base in every FILS file.

## 7. House-number noise test (`sh-hn`)

**Bias check:** confident claimed pairs understate the true-match change rate only mildly.

| House number changed | Train true matches (labels) | Test confident claimed (p ≥ 0.998) | Ratio |
|---|---|---|---|
| US | 12.4% (4.02M pairs) | 9.8% (1.89M) | 1.27 |
| India | 23.7% (2.64M) | 20.7% (2.14M) | 1.15 |
| France | – | 0.92% (693k) | est. true ≈ **1.1%** (× 1.21) |

**Claimed France pairs with a changed house number** (best file; France blend rebuilt as w 0.6 of ber-dec-test3 p
and ber-ce-fr-train CE, which agrees with the best file's claimed set at 99.99%):

| France band | Claimed | Changed | Rate | Up 1–10 | Down 1–10 | Other | Est. match share q |
|---|---|---|---|---|---|---|---|
| [0.93, 0.97) | 6,952 | 768 | 11.0% | 99 | 92 | 577 | 0.10 |
| [0.97, 0.998) | 36,338 | 2,641 | 7.3% | 149 | 369 | 2,123 | 0.15 |
| ≥ 0.998 | 697,510 | 5,604 | 0.8% | 258 | 1,250 | 4,096 | ≈ 1 (at the generator rate) |

- q = 1.1% × claimed pairs in band / changed pairs in band. It assumes band precision is 1, which overstates q.
- US/India (approximate bands, base2 CE): ≥ 0.998 10.6% / 22.1%; lower bands 45–71%. This test cannot be used there,
  because their match noise is too high.

**Probes on top of P-FILS-A2** (validator PASS, NOT submitted; US/India rows unchanged):

| File | France pairs dropped | France S1 affected | S1 turned empty | Exp. LB vs A2 | Exp. France F0.5 |
|---|---|---|---|---|---|
| **P-HN-A** (changed and blend < 0.998) | 3,409 (768 + 2,641) | 2,756 | 228 | **+0.00046** | +0.0030 |
| P-HN-B (all changed) | 9,013 (+ 5,604 at ≥ 0.998) | 5,669 | 851 | −0.00012 | −0.0008 |

- The expected effect is computed exactly per S1 (kept pairs assumed correct; each dropped pair a match with
  probability q of its band).
- P-HN-B loses because its ≥ 0.998 changes occur at the generator rate, i.e. they are mostly true matches.
- Cumulative vs the best file: P-FILS-A2 ≈ +0.0007, then P-HN-A ≈ +0.0005, total **≈ +0.0012 LB**.
- Files: `runs/sh-hn/files/P_HN_A.tsv`, `P_HN_B.tsv`. The France noise profile for the generator chat is in
  `notes/france_noise_profile.md`.
