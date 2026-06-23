# Jivansh's pipeline (jvmusic), read from repo @ 43cc7d9 — updated 26 Sep 01:50

## BASE RECIPE = ber-big (LB 0.9757). decdup is dropped (unshared, "very confident on test" problem).
What ber-big-test (now shared) actually shows:
- Command: `run.py --stages test --reuse /kaggle/input/**/work` with an OLDER code version (no --prior_thr, no decoy
  features, no duplication). It reused ber-block-test, ber-dense2, and from **ber-big-train** (still private):
  cfg.json, model1.json, model.json, val_scores.parquet. Symlinks are not exported, so **cfg is not readable**.
- Its own matching_results.tsv = cfg decoder (thr/f05 from training): 5,869,170 pairs, 1,636,133 / 1,732,544 S1 matched
  (France 246,224, US 625,887, India 764,022). It is NOT the 0.9757 file: the per-country thresholds were applied
  offline with scripts/prior_thresholds.py. So which thresholds are "true" cannot be confirmed from the kernel;
  we use the EXPERIMENTS LB row **US .90 / India .85 / France .97**.
- Old vs current code: identical behaviour when duplication/decoy flags are off (only `cr == ci`), so the regen uses
  the current code + ta patch.
- Flags used for the regen (EXPERIMENTS ber-big-train row): `--stage2 --model xgb --routes tok --frac_a 0.45
  --frac_b 0.45 --cap_tok 20 --cap_dense 20 --cap_rdense 2 --s2_topk 15 --s2_minp 0.005 --neg_rate 0.25
  --drop_s1 0.19 --global_sims` (no decoy_feats, no dup). Reverse + forward dense from ber-dense2.
- With frac 0.45+0.45: A = h<450, B = 450<=h<900, C (decoy odds, unused here) = h>=900; drop = hash(17)%1000<190.

---
## (Superseded) decdup reconstruction

Sources read: scripts/run.py, src/ber/{pipeline,features,metric,io}.py, scripts/{prior_thresholds,kaggle_push}.py, EXPERIMENTS.md.
His kernels are private to me except ber-block-train, ber-block-test, ber-dense (cache kernels). So the flags below are
**reconstructed** from EXPERIMENTS.md + commit order, not read from the kernels. cfg.json of each run would confirm them.

## Run flags (reconstructed)
All runs go through kaggle_push.py: `python run.py --data <ds> --work /kaggle/working/work <args>`, xgb on GPU if nvidia-smi.
- **ber-decdup-train** (0.9871 test-like val): `--stages train --reuse <block-train,dense,dense2 dirs> --routes tok --stage2 --model xgb
  --frac_a 0.35 --frac_b 0.35 --cap_tok 15 --cap_dense 15 --cap_rdense 2 --s2_topk 15 --s2_minp 0.005 --neg_rate 0.2
  --global_sims --decoy_feats --dup_decoys --dup_near 5` (drop_s1 0, rounds 1500). Chosen decoder: thr 0.80 (+excl per tune_decoder).
- **ber-big-train / ber-big-test** (LB 0.9757): train `--stage2 --model xgb --frac_a 0.45 --frac_b 0.45 --cap_tok 20 --cap_dense 20
  --cap_rdense 2 --s2_topk 15 --s2_minp 0.005 --neg_rate 0.25 --drop_s1 0.19 --global_sims` (no decoy feats, no dup);
  test `--stages test --prior_thr --reuse <big-train work, block-test, dense, dense2>`.
  Inconsistency: the LB row says thresholds US .90/IN .85/FR .97; the analysis section says .93/.90/.98.
- The cand parquet in ber-block-train has only tok columns (qi, ci, tok_score, tok_rank), so the key route is absent.
  Reverse dense (`*_dense_rev.parquet`) comes from **ber-dense2, which is private to me**.

## Splits (all hashes on S1 entity_id, polars .hash)
- `drop = hash(17)%1000 < drop_s1*1000` (dropped S1 are removed from candidates before context; used only in big/dropA).
- `h = hash(11)%1000`; A (stage 1) = h < 1000·frac_a; B (stage 2) = next 1000·frac_b; decoy-odds slice C = h ≥ 900.
- Validation = B ∩ `hash(13)%10==0` (~10% of B, ≈27k S1 for decdup). The same rows serve as the stage-2 **early-stopping** set
  and the decoder tuning set, so val F0.5 is slightly optimistic.
- Negative sampling (train rows only): hard = y=1 or rank_q ≤5 on sim_mix/tok/dense; easy negs kept with prob neg_rate,
  weight 1/neg_rate, so the model stays calibrated to the unsampled positive rate (relevant for EM π_s).
- Decoy duplication: records in no GT pair ("decoys") within rank ≤dup_near (rdense ≤2) of an S1 get a virtual copy
  ci+n23 (`m + "#dup"`) BEFORE context features. Applied to the whole train candidate set, so A, B and val are all test-like.
- Stage 1 scores ALL train pairs (A in-sample, acting as competitors) → score_context (p1 rank/gap/sum/margin per qi and ci)
  → restricted to B → s2_filter (p1 rank ≤15 and p1 ≥0.005) → stage 2 trains on B.

## Files written to /kaggle/working/work
- train kernel: symlinks to reused parquets, tokodds_{extra,missing}.parquet, model1.json, model.json, cfg.json,
  **val_scores.parquet (s1, m, y, p)**: stage-2 p on the validation rows, no country.
- test kernel: **test_scores.parquet (s1, m, p)** after the stage-2 filter; output/{matching_results,candidate_pairs}.tsv.
- **No feature tables are saved** for train, val or test (`dump` exists only for the single-stage path).

## Model and decoding
XGB: binary:logistic, hist, eta 0.08, lossguide, max_leaves 255, min_child_weight 5, subsample 0.8, colsample 0.8,
lambda 1, max_bin 256, 1500 rounds, early stop 100 on val logloss. Batched QuantileDMatrix.
- `decode(thr, excl)`: exclusivity (each m keeps only its max-p S1), then p ≥ thr.
- `decode_f05(excl)`: exclusivity → floor 0.02 → per S1 choose top-k maximising (1+b²)·Σ_{i≤k}p/(k+b²·Σp), vs empty = Π(1−p).
  This is a ratio-of-expectations approximation, not the exact decoder in research/f05_decoder.py.
- tune_decoder: grid thr 0.20–0.95 step .05 + .97/.98/.99 × excl, plus decode_f05; keeps the best by macro F0.5.
- `prior_thresholds`: bands [.5,.7,.8,.85,.9,.93,.95,.97,.98,.99,1.01]; val TP per S1 per band per country (unlabelled
  country = mean of labelled) ÷ test pairs per S1 per band = est. precision; threshold = lowest edge where every band
  above has prec ≥ 0.78. `decode_by_country`: exclusivity then the country threshold. **The 0.9757 submission used this path.**
- Metric `macro_f05(pred, truth, s1_ids)`: exact per-S1 F0.5, singletons included via s1_ids.

## Feature columns (stage 1 = 88, stage 2 = 99)
- Routes tok/dense/rdense: `{r}_score, {r}_rank, {r}_score_{gap_q,rank_q,gap_c,rank_c}, {r}_score_margin_{c,q}` (24); `n_cand_q, n_cand_c`.
- Global sims: `g_name, g_addr, g_name_rank_c, g_name_twins_c, g_name_twins_q, g_addr_rank_c, g_mix, g_name_margin_c, g_mix_margin_c, g_mix_rank_c`.
- Pair: `n_ratio n_tset n_tsort n_partial n_jw n_clean_tset n_clean_ratio n_alt_tset n_compact_ratio n_compact_partial n_acr_a n_acr_b
  n_widf n_widf_max n_shared n_len_a n_len_b legal_eq legal_missing b_is_web a_ratio a_tset a_partial a_tsort a_words_tset a_widf
  a_widf_max a_shared num_tset num_first_eq num_first_ratio num_first_lev num_first_absdiff num_first_lendiff num_count_a num_count_b
  a_len_a a_len_b b_addr_empty x_nameb_in_addra` (40).
- Decoy (--decoy_feats): `dec_n_extra dec_n_missing dec_extra_min dec_extra_sum dec_missing_min dec_missing_sum num_first_signed`.
- `src, sim_mix, sim_mix_gap_q, sim_mix_rank_q, sim_mix_margin_q`.
- Stage 2 only: `p1, p1_rank_q, p1_gap_q, p1_sum_q, p1_n50_q, p1_rank_c, p1_gap_c, p1_sum_c, p1_n30_c, p1_margin_q, p1_margin_c`.
- Country is never a feature. It exists only in s1n and is joined for grouping.
