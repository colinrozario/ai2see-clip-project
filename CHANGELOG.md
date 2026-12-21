# Changelog

All notable changes per checkpoint. Each checkpoint is tagged (`cp1`, `cp2`, ...) so earlier versions stay reproducible.

## [Unreleased]
### Added
- `docs/`: code documentation generated with [CodeWiki](https://github.com/FSoft-AI4Code/CodeWiki) 2.0.0 (provider `claude-code`, model `claude-sonnet-5-5`) from commit `9261131`, then checked by hand against the source. `docs/overview.md` is the readable page; `docs/index.html` is CodeWiki's viewer for GitHub Pages. No code changes.

## [cp1] — Checkpoint 1: Find the moment
### Added
- `main.py index` / `main.py search` CLI and the `clipsearch/` package.
- 2 fps PTS-grid sampling, 11-view multi-crop SigLIP2 B/16 embeddings, fp16 on-disk index with manifest.
- Embedding reuse for unchanged views (fixed cameras), which halves encoder work.
- Before/after query parser with reference-episode masking (`clipsearch/temporal.py`) and unit tests.
- Contact sheet, answer-format checker, and dev-set ablation runner with hand-labelled dev queries (`experiments/`, experiments only).
- `NOTES.md` with model comparison, ablations, measurements and the Q05 failure analysis.
