# Edit-type features for dec stage 2: plan (STEP 0), 26 Sep

Goal: describe HOW a candidate name/address differs from its S1 (typo, abbreviation, category swap, added
city, shifted house number), never WHICH words differ, so that a model learned on US/India transfers to
France, where the dec word log-odds score French qualifiers as "unknown".

## 0. Sources read
- His repo @ 7fad2e8: src/ber/{normalize,features,pipeline}.py, scripts/{run,ce_data}.py, EXPERIMENTS.md.
- jvmusic/ber-dec-test (shared): embedded code tarball + log. Its code is **byte-identical** to the base of
  my kernels/ta-regen-train/code (the version before --train_countries / --swap_ab / --odds_extra). The only
  difference from the current repo is `prior_thresholds` using all test S1 instead of scored S1 (test-only).
- kernels/ta-regen-train (my --save_s2 / --save_s2_dup patch), notes/his_pipeline.md, runs/ta-sim/conclusions.md,
  notes/sib_context.md, ledger rows (ta-regen-train-big, sib-check).
- NOT readable by me: jvmusic/ber-dec-train (cfg.json, model*.json, tokodds_*, val_scores), ber-dec-test2/3,
  ber-cescore-dec, ber-decswap-train (403).

## 1. The exact ber-dec-train recipe
ber-dec-test runs `run.py --stages test --prior_thr --reuse /kaggle/input/**/work` and its log shows it reuses
`jvmusic/ber-dec-train/work/{cfg.json, model1.json, model.json, tokodds_extra.parquet, tokodds_missing.parquet,
val_scores.parquet}` + ber-dense2 (dense, dense_rev) + ber-block-test. The train flags live only in that private
cfg.json, so they are reconstructed from EXPERIMENTS and checked against what the test kernel shows:

```
--stages train --reuse '/kaggle/input/**/work' --routes tok --stage2 --model xgb
--frac_a 0.45 --frac_b 0.45 --cap_tok 20 --cap_dense 20 --cap_rdense 2 --s2_topk 15 --s2_minp 0.005
--neg_rate 0.2 --global_sims --decoy_feats          (drop_s1 0, no dup_decoys, rounds 1500, jobs 4)
```
Checks that agree:
- dec-test chunk width 93 = qi, ci, cr, s1, m + 88 stage-1 features = big's 81 + 7 decoy features
  (dec_n_extra, dec_n_missing, dec_{extra,missing}_{min,sum}, num_first_signed) -> `--decoy_feats` is on.
- Test pairs pruned 117.8M -> 65.0M: caps tok 20 / dense 20 / rdense 2 (big: 65.5M on train).
- "dec's 94k clean validation S1" (+1,335 CE-seen = ~96k): 10% of a 45% slice of 2.2M S1 with NO drop
  (big with drop 0.19 gives 78k) -> `drop_s1 0`.
- Decoy odds are fitted on slice C = hash(11)%1000 >= 900 (no drop), FR_EQUIV added.
- Stage-2 output: dec test_scores = **jvmusic/ber-dec-test work/test_scores.parquet, 7,202,941 rows (s1, m, p)**
  (4.16 per S1). This is the key set STEP 3 must match.

What I cannot confirm without his cfg.json: rounds (1500 default) and that no other flag was set. STEP 2 is
compared against a control arm trained in the same kernel, so this does not affect the delta.

## 2. The shards STEP 1 uses (and how they differ from dec)
kavyachetwani/ta-regen-train v2 = **ber-big** recipe, not dec: drop_s1 0.19, neg_rate 0.25, **no decoy features**.
work/s2feat_train/part_*.parquet: B slice, 3,527,091 pairs, 781,941 S1 (US 470k / IN 312k), columns
qi, ci, s1, m, y, is_val, hard, 93 stage-2 features, country. Text comes from jvmusic/ber-block-train
train_s1n / train_s23n by qi / ci. Also s2dup_train (same B slice, decoy-duplicated density, with p_s2).

To make the STEP 1 baseline "dec-like", I recompute dec's 7 decoy features for these pairs with HIS code
(fit_token_odds on slice C + add_french_equivalents + decoy_features). The remaining difference from dec is
that p1 / p1_* come from big's stage 1 (without decoy features) and the drop/neg settings. STEP 1 is a signal
check. The real dec comparison is STEP 2.

## 3. Features (src/edit/edit.py, polars + rapidfuzz cpdist, no Python loop per pair)
Inputs are his normalised fields only: name_core (tokens split on " "), addr_clean, addr_words, addr_nums
(first house number = first token, numeric part `^(\d+)`, as his num0 / num_first_signed).

**Name alignment** (S1 tokens A, candidate tokens B):
1. Explode every (pair, i, j) token pair (~12-16 per pair) and compute sim = fuzz.ratio/100 with cpdist.
   Also compute an abbreviation flag: the shorter token (len >= 1) is a subsequence of the longer one that
   starts with the same letter, and len ratio <= 0.6 ("ets" ~ "etablissements", "intl" ~ "international").
2. Greedy max-similarity 1-to-1 matching, done vectorised as iterated "locally dominant edges" (an edge that
   is the best for both its i and its j is taken, those i / j are removed, repeat until stable; ties broken
   by position). This yields exactly the global greedy matching. An edge is accepted only if sim >= 0.5 or abbrev.
3. Initials: an unaligned token equal to the first letters of >= 2 consecutive unaligned tokens on the other
   side counts as one abbreviation ("dv" ~ "dupont valentin").
4. Unaligned tokens get a gap id (number of aligned anchors before them). A drop and an add in the same gap
   are a **semantic substitution** (positional pairing; they are by construction < 0.5 similar).

| feature | definition |
|---|---|
| n_exact | aligned and equal |
| n_sub_typo | aligned, not equal, sim >= 0.75, not abbrev |
| n_sub_weak | aligned, 0.5 <= sim < 0.75, not abbrev *(extra: the band between typo and semantic)* |
| n_sub_abbrev | prefix / subsequence / initials |
| n_add, n_drop | unaligned candidate / S1 tokens (raw, before semantic pairing) |
| n_sub_semantic | drop + add pairs in the same gap |
| add_in_s1_addr, add_in_cand_addr | number of added tokens that occur as a token of S1's / the candidate's addr_clean (city-like) |
| add_idf_max, add_idf_min, drop_idf_max | idf of added / dropped tokens; df = number of S2/S3 name_core records of the same country containing the token, in the same split (unsupervised; country is only a grouping key, never a feature). -1 if none |
| add_len | max char length of an added token |
| add_is_numeric | an added token contains a digit |
| add_pos_prefix, add_pos_suffix, add_pos_middle | counts of adds before the first / after the last / between S1 anchors |
| only_diff_is_one_semantic_sub | n_sub_semantic = 1 and everything else exact |
| only_diff_is_one_add, only_diff_is_typos *(extra)* | exactly one pure add, all else exact ("club projets" -> "club projets france"); only typo/abbrev differences |

**Address** (same alignment on addr_words, order-free: components are reordered, so semantic subs =
min(#unaligned drops, #unaligned adds) instead of the gap rule):
| feature | definition |
|---|---|
| addr_n_exact, addr_n_typo, addr_n_add, addr_n_drop, addr_n_sub_semantic | as for names |
| hn_same_street_diff | first house number equal and addr_n_sub_semantic + addr_n_add + addr_n_drop > 0 |
| hn_delta_signed | nb - na (raw, clipped to +-1e4); hn_delta_rel = (nb - na) / max(na, 1). NaN if missing |
| addr_near_identical | no semantic sub / add / drop in the address words and the house number equal or missing |
| cat_swap_same_addr | addr_near_identical and name n_sub_semantic >= 1 (the "Comite -> Musique" pattern) |
| same_name_diff_street_same_hn | name all exact/typo and hn equal and addr_n_sub_semantic >= 1 |

That is ~33 features. They go into stage 2 only (stage 1 only if STEP 1's no-p1 arm shows a gain, see 5).

**Hard rule, enforced by an assertion in every kernel:** on a 200k-pair sample, apply a consistent random
**letter cipher** (a random permutation of a-z, and a separate one of 0-9) to every normalised string of both
sides (names AND addresses AND the idf pool), recompute, and assert every feature is bit-identical. Any word
list, word odds or word embedding breaks this. Character similarity, prefix/initials, idf, in-address and
numeric tests all survive it.
Note: the literal "replace every token by a random code" version cannot hold, because typo detection needs
character similarity, which your spec asks for. The cipher removes word identity but keeps spelling
structure. I also assert that edit.py loads no data file and holds no word constants (the only string
constants are " " and the digit regex).

## 4. What already exists vs what is new
| existing feature | covers | what is new here |
|---|---|---|
| n_tset / n_ratio / n_tsort / n_jw / n_partial (name_core), n_clean_* | overall similarity | the decomposition: one "lycee"-for-"ecole" swap and one typo can have the same ratio |
| dec_n_extra, dec_n_missing (dec only) | exact set differences of name_core | a typo counts there as 1 extra + 1 missing; the alignment tells typo, abbrev and semantic swap apart |
| dec_extra_min/sum, dec_missing_min/sum (dec only) | **lexical** word log-odds (US/IN + FR_EQUIV) | replaced by word-free descriptors (idf, in-address, length, position, numeric) |
| n_widf, n_widf_max, n_shared (his TokenSpace idf) | idf of SHARED tokens | idf of ADDED / DROPPED tokens, per-country pool |
| n_acr_a / n_acr_b | whole name = acronym of the other | per-token abbreviation / initials inside a longer name |
| x_nameb_in_addra | partial_ratio(candidate name, S1 address) | token level: is the ADDED token in either address (a city added to the name) |
| num_first_eq / absdiff / lev / ratio / lendiff, num_first_signed (dec) | house-number equality and log shift | hn_delta_rel; the interaction with street-word swaps (same number, different street) |
| a_tset / a_ratio / a_words_tset / a_widf | overall address similarity | street-word semantic swaps; addr_near_identical x name semantic swap |
| legal_eq / legal_missing | legal form (name_core drops legal words) | nothing, kept as is |
| tri_* (ber-tri, no gain), sib_* (my sib-check: +0.00036, not adopted) | candidate vs other candidates | not repeated |

Honest expectation: stage 2 looks saturated on validation (decswap +0.0001, sib +0.00036, triangle 0).
US and India share English qualifiers, so the lexical odds already work there and validation / US<->India LOCO
may show little. The gain we want is on France, which has no labels. So STEP 1 adds one test that mimics
France's situation directly (the OOV test below).

## 5. STEP 1: edit-quick (CPU kernel, ~2-2.5 h, my estimate)
Sources: kavyachetwani/ta-regen-train (s2feat_train, s2dup_train), jvmusic/ber-block-train (train_s1n/s23n,
train_cand), jvmusic/ber-dense2 (train_dense, train_dense_rev, for the slice-C odds fit),
jvmusic/ber-block-test (test_s1n/s23n), jvmusic/ber-dec-test (test_scores), jvmusic/ml-challenge (GT).
1. Load shards; assert no duplicate (s1, m); assert shard S1 in B (recompute the hash with the kernel's polars
   and log the overlap, as ta-sim did).
2. Dec features: fit odds on slice C (US+IN for CV, the SOURCE country only for each LOCO direction).
3. Edit features for the 3.53M B pairs (1M-pair chunks, NaN rates, timings) + cipher assertion.
4. Arms: BASE = 93 shard features + 7 dec features; EDIT = BASE + ~33 edit features. His XGB params (CPU
   hist), his negative sampling (hard kept, easy negatives at 0.2, weight 5), <= 1500 rounds, early stopping on
   a 10% inner group split of the TRAINING fold (never on the evaluated fold).
   - CV: GroupKFold(3) by S1 over B -> out-of-fold p -> his decode_f05(excl) and his threshold grid ->
     macro F0.5 overall / US / India / singletons / matched, with the S1 id list = B S1 (S1 without pairs
     count as empty predictions, identical in both arms).
   - LOCO US->IN and IN->US, two variants: (a) all stage-2 features, (b) **no p1_\*** (p1 was fitted on both
     countries, so (a) leaks the target country; (b) is the clean transfer test and also the stage-1 signal).
   - **OOV test (added, the France mechanism):** evaluate the CV models with dec_extra/missing_min/sum set to
     0 on the evaluated fold, i.e. every word "unknown", as French words are. Report how much each arm loses.
   - Hard pairs = n_tset >= 93: logloss and AUC per arm. margin<0.05 bucket. Density: score s2dup rows with
     the fold models (test-like decoy density, evaluation only).
   - Feature gain table (EDIT arm).
5. France: edit features on all 7.2M dec test pairs; distribution per country (test US / IN / FR vs train B),
   mean of each feature by p band (>= .998, .02-.998, .3-.9); the 30 France pairs with the highest
   n_sub_semantic (tie-break: closest to p = 0.5), with both names, both addresses and dec p. Report-only
   counters for your listed patterns ("+ france", city added = add_in_s1_addr, "ei" added): string checks in
   the REPORT only, never features.
Outputs: progress.log, metrics.json (written in a finally block), edit_quick_report.md, feature_gain.csv,
france_top30.csv, dist_by_country.csv.

**Gate (yours):** LOCO improves in both directions, or hard-pair logloss drops >= 3% with CV not worse.
I will apply it to LOCO variant (b) and report (a) alongside. I will report the OOV test next to the gate but
not count it unless you say so.

## 6. STEP 2: edit-dec-train (GPU, ~1.5 h, only after the gate and your OK)
- Code = the ta-regen-train code copy (= dec-test's code) + save_s2 patch + `--edit_s2`: edit features are
  joined to the stage-2 tables inside collect() (after the ctx join) and in the test stage the same way.
- Flags = the dec recipe above + --save_s2 + --edit_s2. Same hash slices, rng seeds 0/1, neg_rate 0.2.
- **Control in the same kernel:** stage 2 is also fitted WITHOUT the edit features on the same stage-1
  output (one extra GPU fit, ~5 min), so the delta is paired and does not depend on GPU non-determinism in the
  stage-1 retrain or on the unreadable dec cfg.
- Clean validation set: dec's clean set excludes the S1s the CE trained on. ce_data.py picks them as
  rng(0).choice(160k) among S1 not in BIG's val set. I will rebuild that list from my big regen val set and
  accept it only if it hits exactly 1,335 dec validation S1. Otherwise I report the full validation set and say so.
  His 0.9865 (dec alone) can't be recomputed by me (ber-dec-train is private); the control arm is the reference.
- Saves: s2feat shards with edit features, val_scores.parquet (s1, m, y, p) + val_scores_ctrl.parquet,
  model.json, model1.json, cfg.json, tokodds_*.
- Report: val F0.5 EDIT vs CONTROL (vs 0.9865 for reference), per country, singletons, margin<0.05.

## 7. STEP 3: edit-dec-test (only if STEP 2 >= control)
- `--stages test` with the retrained model; the edit idf pool is test_s23n by country.
- I propose a **CPU** kernel instead of GPU: ber-dec-test itself ran on CPU (xgb predicts on CPU), so this
  saves GPU quota. Your call.
- test_scores.parquet (s1, m, p); key overlap % with jvmusic/ber-dec-test test_scores (7,202,941 keys).
- Band counts per country (p >= .998, .02-.998, .3-.9, per S1) vs dec: France's mid band should shrink.
- Standalone submission: exclusivity, then US / India 0.80 and France at the threshold where France's
  predicted pairs per S1 equal those of the best LB file, matching_results_dec_cebase_frv2_frce.tsv
  (0.983051) from jvmusic/ber-probes. Official validator inside the kernel -> PASS. Not submitted.

## 8. Logging, bookkeeping, limits
- Every kernel: main() wrapped with finally -> progress.log + metrics.json; timestamped lines per sub-step,
  row counts before/after every join/filter, NaN rates per feature, RSS memory, shapes, chunk progress.
- Assertions: unique (s1, m); y never in the feature list (and no column derived from GT); cipher invariance.
- Ledger row per run (source kernels, CPU/GPU hours). Poll every 60-120 s.
- Concurrency: at most 1 CPU kernel from this chat (the s3-* chat also runs CPU kernels); GPU only if no
  other GPU kernel of mine is running.
- Files: src/edit/edit.py (the canonical module, embedded into each kernel by a build.py, the same pattern as
  ta-regen-train), kernels/edit-quick, kernels/edit-dec-train, kernels/edit-dec-test, runs/<same>.
