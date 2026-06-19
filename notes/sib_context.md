# Sibling-feature context (STEP 0), read from jvmusic repo @ 43cc7d9, 26 Sep

Companion to notes/his_pipeline.md (splits, decoder, full feature list). This note is only what the sibling work needs.

## Access (checked with the kaggle CLI as kavyachetwani)
- Readable: jvmusic/ber-block-train (train_s1n, train_s23n, train_cand), jvmusic/ber-block-test (test_*),
  jvmusic/ber-dense (train/test_dense, k=30), **jvmusic/ber-dense2** (train/test_dense k=30 + train/test_dense_rev k_rev=5;
  supersedes ber-dense), jvmusic/ber-dec-test, ber-big-test, ber-xgb-test (code only matters).
- NOT readable: jvmusic/ber-decdup-train, ber-dec-train, ber-decdup-test. So his decdup cfg.json / val_scores / models are
  not available to me. The flags are reconstructed (his_pipeline.md) and are what ta-regen-train runs.

## Fields reused (all precomputed in *_s1n / *_s23n parquet by his normalize.py; I do not re-normalise)
- `name_core`: name_clean without titles and LEGAL words (incl. and/of/de/la...). Tokens split on " ".
- `name_clean`, `name_legal`: available, not needed for siblings.
- `addr_clean`: accent-free, EN/FR abbreviations expanded, street/saint/st -> "st", leading zeros stripped.
- `addr_nums`: the digit-bearing tokens of addr_clean in order. **First house number = first token of addr_nums**
  (his `num0` in features._derived); numeric part via regex `^(\d+)` (his `num_first_signed`).
- `country`: s1n only, used for sampling/reporting.
- Row order: qi = row in *_s1n, ci = row in *_s23n. Entity ids via `entity_id`.
- From features.py: `FR_EQUIV` (EN -> list of FR qualifier words). For "extra word" matching I canonicalise every token by
  mapping FR -> its first EN key (inverse map), on both sides.

## Candidate files and caps (his best recipe = ber-decdup: tok 15 ∪ dense 15 ∪ rdense 2, key route absent)
- train_cand.parquet (ber-block-train): qi, ci, tok_score, tok_rank (k=30).
- train_dense.parquet (ber-dense2): qi, ci, dense_score, dense_rank (k=30).
- train_dense_rev.parquet (ber-dense2): qi, ci, rdense_score, rdense_rank (top-5 S1 per S2/S3).
- `load_candidates` = full outer join on (qi, ci), keep rows with tok_rank<=15 OR dense_rank<=15 OR rdense_rank<=2.
  This union is the "full pre-filter candidate set" (~25-30 per S1) and is my neighbourhood N(s).
- Stage 1 then scores every pair; `s2_filter` keeps p1_rank_q<=15 AND p1>=0.005 (~4.3 per S1) for stage 2.
- Decoy duplication (train only): candidates whose record is in no GT pair and within rank<=5 (rdense<=2) get a virtual copy
  ci+n23 (m = id + "#dup"). The copy is an identical twin: for sibling features it must be handled explicitly (see below).

## What his decoy / triangle features already cover
- `decoy_features` (per pair s-c): dec_n_extra / dec_n_missing (token set differences of name_core, NO FR canonicalisation),
  dec_extra_min/sum, dec_missing_min/sum (word log-odds fit on held-out slice h>=900, FR words get their EN score),
  num_first_signed = sign(Δ)·log1p|Δ| of first house numbers.
- `add_triangle` (ber-tri only, NOT in decdup): candidate vs the S1's anchor = its top-p1 OTHER candidate:
  tri_name, tri_addr (token_set_ratio), tri_anchor_p. One comparison per candidate, anchor chosen by stage-1 p1.
  No gain (0.98302 vs 0.98297).
- Global competition (g_name_twins_q etc.) counts candidates of s or competitors of c by similarity TO s / TO other S1s;
  nothing compares a candidate with the other candidates of the same S1 except the triangle anchor.
- => Sibling counts, component structure within N(s), and shared-added-word/shared-house-number among candidates are new.

## Where stage-2 candidates / features / scores live
- His run.py saves only: model1.json, model.json, cfg.json, tokodds_{extra,missing}.parquet, val_scores.parquet (s1,m,y,p),
  test_scores.parquet (s1,m,p) + output TSVs. **No stage-2 feature tables.** And decdup-train is private to me anyway.
- ta-regen-train (my account, another chat; GPU, RUNNING on 26 Sep) re-runs the reconstructed decdup recipe with a
  `--save_s2` patch that writes work/s2feat_train/part_*.parquet: qi, ci (dup copies have ci>=n23), s1, m (+"#dup"),
  y, is_val, hard, all 99 stage-2 columns, country. It saves **train + val only; no test features** (test stage not run).
  If it completes, STEP 2 keys = (qi, ci) of those files and STEP 3-A/B can train from them without re-featurising.
- Stage-2 test pairs exist only inside a test run (ctx after s2_filter), not as a file; they would need the test stage of
  the regenerated model (ta-* or an equivalent patched run).

## Sibling handling of duplicated decoys (for STEP 2)
A virtual copy (ci+n23) of a decoy is an exact twin, so it would give every duplicated decoy one "free" sibling at sim 1.0
and leak the duplication. Test has real extra decoys, not twins. Sibling features in train will be computed on real records
only (cr = ci mod n23) and copied to the virtual copy; the question of whether the virtual copy should count as a sibling of
the original is left for STEP 2/3 (it models test's 2x density, but its similarity is exactly 1.0, unlike real siblings).
