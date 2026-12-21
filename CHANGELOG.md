# Changelog

All notable changes per checkpoint. Each checkpoint is tagged (`cp1`, `cp2`, ...) so earlier versions stay reproducible.

## [Unreleased]
### Added
- `docs/`: code documentation generated with [CodeWiki](https://github.com/FSoft-AI4Code/CodeWiki) 2.0.0 (provider `claude-code`, model `claude-sonnet-5-5`) from commit `9261131`, then checked by hand against the source. `docs/overview.md` is the readable page; `docs/index.html` is CodeWiki's viewer for GitHub Pages. No code changes.

## [cp3] — Checkpoint 3: rejecting requests with no matching evidence
Frozen baseline: the cp2 code (`48f976e`) was run unchanged on the 20 requests before any change; results are in `results/cp2_baseline/`.
### Added
- NOT_FOUND output `{"id", "status": "NOT_FOUND"}` via the main-object test (`clipsearch/reject.py`, `OBJECT_TAU = 0.105`), on by default; `Searcher(reject_tau=None)` restores cp2 behaviour.
- Calibration set kept apart from the evaluation requests: `experiments/calib_positives.json` (P01–P18) and `experiments/calib_negatives.json` (N01–N18), labelled in `experiments/dev_labels.json` (empty list = absent).
- `experiments/rejection_signals.py` (candidate signals), `experiments/reject_eval.py` (calibration sweep and held-out evaluation), `experiments/compare_results.py` (per-request baseline vs cp3 table).
- `tests/test_reject.py`; `scripts/check_answers.py` now requires NOT_FOUND items to be exactly `{id, status}`.
- `results/cp2_baseline/`, `results/cp3/` (answers, contact sheet, ranked evidence, comparison, cost), `results/cp3_reject_eval.json` (first rule, held out) and `results/cp3_object_eval.json` (shipped rule, held out).
- NOTES C3.1–C3.7.
### Changed
- `answers.json` and `contact_sheet.jpg`: 20 requests. Q14, Q18 and Q20 are rejected (correct); Q06, Q07 and Q08 are rejected (genuine matches lost); Q19 is rejected (it was a wrong moment before). Total correct 15/20, as for the baseline.
- `Searcher.evidence()` and the rejection check in `Searcher.answer()`; version 0.3.0.
### Rejected during this checkpoint
- Weakest-word rule: 22/32 on calibration but 10/20 held out; kept in `clipsearch/reject.py` for the record, not used (NOTES C3.3–C3.4).
### Not changed
- CLI, index format, indexer and the FOUND output format.

## [cp2] — Checkpoint 2: four videos, 13 queries
Frozen baseline: the cp1 code (`9261131`, tag `cp1`) was run unchanged on V1–V4 with Q01–Q13 before any code change; results are in `results/cp1_baseline/`.
### Added
- `clipsearch/action.py`: action-aware re-scoring for momentary-action queries (getting up, reaching, bending, ...). Change bonus of the query's best-matching view, no smoothing for those queries. Defaults `ACTION_WEIGHT = 1.0`, `ACTION_LAG_S = 0.5` in `clipsearch/search.py`.
- `tests/test_action.py`: footage-free regression test of the investigated Q13 failure (fails with the action term disabled).
- `scripts/ranked_evidence.py` (top-k moments per query) and `scripts/compare_evidence.py` (the same frames scored before and after the change, plus a comparison sheet).
- `experiments/action_ablation.py` (component ablation and controls) and `experiments/measure_cost.py` (latency and memory before and after).
- `experiments/dev_labels.json`: windows for Q06–Q13; `experiments/dev_eval.py`: `--action` and `--lag` sweeps.
- `results/cp1_baseline/` and `results/cp2/`: answers, contact sheets, ranked evidence, evidence comparison, cost.
- NOTES sections C2.1–C2.5.
### Changed
- `answers.json` and `contact_sheet.jpg` now cover the 13 cp2 queries over 4 videos. Q11 33.0→27.5 s (both correct), Q12 47.5→53.5 s (fixed), Q13 9.0→9.5 s (fixed); Q01–Q10 unchanged.
- `Searcher.frame_scores` is split into `view_sims` + aggregation (same results). Version 0.2.0.
### Not changed
- CLI, index format, indexer and the outputs for non-action queries; a cp1 index still works with the cp2 code.

## [cp1] — Checkpoint 1: Find the moment
### Added
- `main.py index` / `main.py search` CLI and the `clipsearch/` package.
- 2 fps PTS-grid sampling, 11-view multi-crop SigLIP2 B/16 embeddings, fp16 on-disk index with manifest.
- Embedding reuse for unchanged views (fixed cameras), which halves encoder work.
- Before/after query parser with reference-episode masking (`clipsearch/temporal.py`) and unit tests.
- Contact sheet, answer-format checker, and dev-set ablation runner with hand-labelled dev queries (`experiments/`, experiments only).
- `NOTES.md` with model comparison, ablations, measurements and the Q05 failure analysis.
