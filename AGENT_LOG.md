# Agent log

Coding agent: Claude Code (Claude Opus 5.5), driven by me. Each entry follows **instruction → check run → decision**.
Only real entries from this project are recorded here. Private chat transcripts are not included.

## Checkpoint 1

### 1. Environment
- **Instruction:** "Install CUDA torch, start Phase 0."
- **Check:** `nvidia-smi` showed an RTX 2050 (4 GB), but `torch.cuda.is_available()` was `False`. The global torch was a CPU-only build (`2.11.0+cpu`).
- **Decision:** Install the cu128 torch build into a project-local `.venv` rather than replacing the global install. Verified with a GPU matmul.
  The code auto-selects CUDA and falls back to CPU, because the evaluator's hardware is unknown.

### 2. Make the evaluation set harder before choosing a model
- **Instruction:** "Continue with Phase 1."
- **Check:** The first index (SigLIP2 B/16, full frame only) already put all 5 task queries in the right window. Five easy queries cannot separate
  design choices.
- **Decision:** I hand-labelled 9 extra dev queries (paraphrases plus harder person-level ones) and added a separation metric. Every
  ablation (model, view aggregation, fps, residual scoring) was then judged on 14 queries. The labels live in `experiments/` and are never read by `main.py`.

### 3. Q05 retrieved the bus it was told to exclude
- **Check:** With max-view aggregation, Q05 returned V2 @ 17.0 s, a frame with the bus in shot. Per-frame Q05 scores correlated with "the bus" at r = +0.67,
  against +0.24 for the main clause alone.
- **Decision:** Added a before/after parser and episode mask (`clipsearch/temporal.py`) instead of tuning prompts. Q05 is now correct for all 3 models tested.
  Unit tests cover the parser.

### 4. Verifying an agent-written speed-up
- **Check:** The agent proposed decoding straight to 960×540 instead of 1080p. Before accepting it, I compared embeddings from both index builds.
  Mean per-view cosine was 0.994 (min 0.962), and dev-set results were identical.
- **Decision:** Kept it, because indexing is about 25 % faster with no measurable retrieval change.

### 5. Agent bug caught by inspection
- **Check:** A parser unit check printed `entities=['the bus', 'the bicycle are gone']`. The state suffix had not been stripped.
  `cat -A` showed the agent's patch script had written a literal backspace character (`\b` inside a non-raw string) into the regex.
- **Decision:** Replaced the control characters, scanned all source files for `\x08`, and added unit tests (`tests/test_temporal.py`) that fail on that regression.

### 6. Choosing the final model when the dev set ties
- **Instruction:** "We need to pick the final model, and build it so the assignment score is maximised."
- **Check:** All 5 models tied at 11/15 hits. A per-query separation table showed SigLIP2 B/16 ahead on small or far objects (Q05, D07, D10) and B/32 ahead on large vehicles.
  A z-scored ensemble of the two gave the identical 11/15.
- **Decision:** SigLIP2 B/16, because unseen MEVA cameras are mostly wide shots with small people. No ensemble, because it doubled the cost for no gain.
  For efficiency I added and verified view-embedding reuse (half the encoder work; cosine 0.996 to full computation; same dev results).
