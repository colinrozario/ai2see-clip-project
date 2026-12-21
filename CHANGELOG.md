# Changelog

All notable changes per checkpoint. Each checkpoint is tagged (`cp1`, `cp2`, ...) so earlier versions stay reproducible.

## [Unreleased]
### Added
- `docs/`: code documentation generated with [CodeWiki](https://github.com/FSoft-AI4Code/CodeWiki) 2.0.0 (provider `claude-code`, model `claude-sonnet-5-5`) from commit `9261131`, then checked by hand against the source. `docs/overview.md` is the readable page; `docs/index.html` is CodeWiki's viewer for GitHub Pages. No code changes.

## [cp4] — Checkpoint 4: final requests, event order, repeated-search latency
Frozen baseline: the cp3 code (tag `cp3`) was run unchanged on all 24 requests first; results are in `results/cp3_frozen_on_cp4/`.
### Added
- `REPORT.md`: the two-page cp4 report.
- `scripts/benchmark.py`: index build (fresh process ×3), cold start (fresh process ×3) and warm per-request latency (1 warm-up and 5 timed passes, GPU-synchronized, caching disclosed). Results in `results/cp4_bench/` (`baseline.json`, `final.json`, and the control `baseline_rerun.json`).
- `Encoder.encode_queries()`; `Searcher(batch_text=True)` encodes all of a request's texts in one call (`False` = cp3 path).
- `experiments/event_queries.json` (E01–E06): my own event-order validation queries, labelled in `dev_labels.json`, with Q21–Q24 labels.
- `results/cp4/` (answers, contact sheet, ranked evidence, comparison) and `results/cp4_parser/`.
- Tests: leading relation clause, perfect-tense tails, clothing versus accessories, one encoder call per request, empty request. 24 tests in total.
- NOTES C4.1–C4.5; AGENT_LOG 17–21.
### Changed
- `clipsearch/temporal.py`: "After/Before X, Y" leading clauses; "has arrived/appeared/…" tails; no "the" before "someone"; a gerund reference becomes "a person …".
- `clipsearch/reject.py`: clothing is a detail, never the rejection object.
- `clipsearch/search.py`: one text-encoder call per request; an empty request returns NOT_FOUND.
- `clipsearch/indexer.py`: GPU-synchronized stage timers (decode, views, embed) in the manifest. Measurement only; the embeddings are bit-identical.
- `experiments/compare_results.py`: `--names`; unchanged rows are no longer labelled.
- `answers.json` and `contact_sheet.jpg`: 24 requests, 19/24 against my labels; version 0.4.0.
- Warm latency: median 33.4 → 20.5 ms and p95 52.5 → 29.5 ms, with identical answers.
### Not changed
- CLI, index format, sampling, views, model, the rejection threshold, and the FOUND/NOT_FOUND formats.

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
