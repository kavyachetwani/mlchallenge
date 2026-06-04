# Amazon ML Challenge 2026: Business Entity Resolution (rules for every agent)

TASK: For each Source-1 (S1) entity, output the set of matching S2/S3 entity_ids (0..many).
Metric: F0.5 PER S1 ENTITY, macro-averaged. Truth empty -> 1.0 only if prediction empty, else 0. Precision-heavy.
Data: dataset/{train,test}/*_source{1,2,3}.tsv, train_ground_truth.tsv. ALWAYS pd/pl read with sep="\t".
Scale: train S1 2.2M (US 60 / IN 40), test S1 1.73M (IN 47 / US 38 / FRANCE 15 = ~259k, unseen in train).
Names repeat a lot (1.54M unique / 2.2M), addresses rarely: the address is the separator between entities.
Most addresses have no postcode; components are reordered ("OH, Columbus, 5559 Orville Avenue").
Data looks synthetic: noise comes from rules (abbreviations, reordering, dropped parts, typos, junk like "<<", "Unit Unit").

HARD RULES
- Never hard-code, filter or one-hot {US, India}. country is an open string. Never use country or raw tokens as model features.
- Models: MIT or Apache-2.0 only, <=8B params. NO Llama/Gemma/Qwen2.5-3B/jina-v3/Jellyfish. No Unidecode (GPL): use unicodedata NFKD or anyascii.
- No external data, APIs, geocoding, registries, libpostal. Hand-written small dictionaries OK.
- Validation: use research/folds (grouped by S1) + LOCO (train US->eval IN, train IN->eval US). Never re-split.
  Anything fit on labels is fit inside folds. Stage-2 / relational features use OUT-OF-FOLD stage-1 scores only.
- Blocking/candidate search runs over the FULL train S2/S3 pool (realistic distractor density), unsupervised.
- Supervised training may subsample S1 (300-500k, stratified by country). Report which.
- Every run: save outputs under runs/<run_id>/, append one row to ledger.csv:
  run_id, card, cv_kfold_f05, loco_min_f05, blocking_recall, avg_cands, runtime, notes.
- Every submission: output/matching_results.tsv + output/candidate_pairs.tsv, then
  python3 utils/validate_submission.py --matching ... --candidate ... --test-dir dataset/test  must PASS.
- Memory: use polars, chunk by country/city, rapidfuzz cdist/cpdist(workers=-1), sparse_dot_topn.
- Comment every function (organisers review the code).

EXECUTION: EVERYTHING RUNS ON KAGGLE (no git, no local data)
- The dataset lives on Kaggle: DATASET_SLUG = <owner/slug>  (fill in). NEVER download the raw data locally.
- The Kaggle API token is already at ~/.kaggle/kaggle.json. Use the `kaggle` CLI.
- Local project folder = source of truth for code + small results only:
    src/        reusable modules (uploaded to Kaggle as a utility dataset "<user>/er-src", versioned with
                `kaggle datasets version -p src -m "<msg>"`, and attached to kernels)
    kernels/<run_id>/   one folder per run: script.py + kernel-metadata.json
    runs/<run_id>/      ONLY small pulled outputs: metrics.json, reports, recall tables, final TSVs
    ledger.csv, reports/
- Run pattern:
  1. write kernels/<run_id>/script.py
  2. kernel-metadata.json with:
     - "id": "<user>/<run_id>", "code_file": "script.py", "language": "python", "kernel_type": "script"
     - "is_private": true, "enable_internet": true
     - "enable_gpu": true only if needed
     - "dataset_sources": [DATASET_SLUG, "<user>/er-src"]
     - "kernel_sources": [upstream kernels whose outputs you need]
  3. `kaggle kernels push -p kernels/<run_id>`
  4. poll `kaggle kernels status <user>/<run_id>` (sleep 60-120s between polls)
  5. on completion: `kaggle kernels output <user>/<run_id> -p runs/<run_id> --file-pattern "<small files regex>"`
  6. on error: pull the log, fix, re-push.
- Big intermediates (normalised records, candidates, features, OOF/test probs as parquet) STAY on Kaggle in
  /kaggle/working of the kernel that made them. Downstream kernels read them via kernel_sources at
  /kaggle/input/<run_id>/... Record the producing kernel id in the ledger.
- Every kernel writes metrics.json (+ any report .md) so the small results can be pulled.
- Limits: 12h max per session, ~20GB /kaggle/working output, GPU quota ~30h/week per account (spend on
  embedding/cross-encoder only; CPU kernels for everything else). CPU kernels have 4 cores/30GB RAM, so
  chunk and subsample. Check `kaggle kernels list --mine` to avoid blowing through concurrent-session limits.
- Final TSVs for Unstop: pull output/matching_results.tsv + candidate_pairs.tsv to runs/<run_id>/, run
  utils/validate_submission.py (from the dataset's student_resource, pulled once) locally -> PASS.
