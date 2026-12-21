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

## Checkpoint 2

### 7. Freeze the baseline before touching the code
- **Instruction:** "Before editing your code, run your frozen baseline on the new queries and save the results" (brief), and "start Phase 1".
- **Check:** `git diff --quiet HEAD -- clipsearch main.py` passed, so the code was identical to `cp1`. I built a 4-video index with it and saved the answers, contact sheet and top-5 ranked moments to `results/cp1_baseline/`.
  The Q06–Q13 windows were labelled only after that, from full-resolution crops.
- **Decision:** Score the baseline against those labels: 11/13, with misses on Q12 and Q13. Both found the right person at the wrong instant, so I investigated Q13.

### 8. Diagnosing Q13 before changing anything
- **Check:** The per-frame scores showed a flat seated plateau and a tie between 9.0 s and 9.5 s. Switching smoothing off changed the answer from 9.0 s to 9.5 s (correct), but only by 0.0001.
  The embedding of the best-matching view did not change at all from 6.5 to 8.5 s, and changed clearly from 9.0 to 10.5 s.
- **Decision:** Write the explanation and a prediction in NOTES C2.2 first. Then build one change: a change bonus from the query's own view, with no smoothing, for action queries only.

### 9. Agent false positive caught by listing the gated queries
- **Check:** After the change I printed which of the 23 queries the action regex flags. The agent's verb list contained `lift\w*`, which also matches the noun in dev query D05, "an orange boom lift".
- **Decision:** Restricted it to the verb forms (`lift(s|ing|ed)`) and added the noun case to `tests/test_action.py`. Only Q11, Q12 and Q13 are flagged now.

### 10. Is each part of the change needed?
- **Check:** `experiments/action_ablation.py`: no smoothing alone 18/23, bonus plus smoothing 17/23, both together 19/23. Motion from any view (not the query's) 18/23. No gate 19/23, but 15 of the 20 non-action answers move.
- **Decision:** Ship both parts and keep the gate as a safety choice. NOTES records the small margins (Q12 +0.0002) instead of claiming a robust fix.

### 11. Verifying the regression test can fail
- **Check:** With the action weight forced to 0, `test_action_term_finds_the_rising_frame` failed and the other four passed.
- **Decision:** Kept the test. Lesson: I ran this check by editing the working tree, and that state was committed and pushed by mistake (`57d8626`), then reverted in `d0de3d2`.
  From now on, mutation checks run on a temporary copy of the code.

## Checkpoint 3

### 12. Save the previous system's results first
- **Instruction:** "Save your previous system's results before changing it" (brief).
- **Check:** `git diff --quiet HEAD -- clipsearch main.py` passed against the cp2 code. Ran it on all 20 requests and saved the output to `results/cp2_baseline/`.
  Then labelled Q14–Q20 from the footage. For the helmet, an HSV scan of every V4 sample found only a static door-frame strip.
- **Decision:** Baseline 15/20, with 4 false matches. Scores of absent requests (0.125–0.154) overlap genuine ones (down to 0.115), so a score threshold cannot work.

### 13. Calibration set kept apart from the evaluation requests
- **Check:** The brief allows a small labelled calibration subset, evaluated separately.
- **Decision:** All tuning on my own queries: D01–D10, P01–P18 and N01–N18, each checked on the baseline answer frames. Q01–Q20 were never used to pick a rule or a threshold.

### 14. First rule failed on the held-out requests
- **Check:** The weakest-word test scored 22/32 on calibration. Its threshold was written into NOTES first, then run once on Q01–Q20: 10/20, with 6 genuine matches lost.
  Every lost one hinged on a small detail (shoe colour, a camouflage pattern, a 15 px hydrant).
- **Decision:** Recorded it as a negative result and disabled it by default. Calibration had been unrepresentative, so I enlarged it with detail-rich queries and tested only the main object.

### 15. Main-object rule, operating point chosen for zero genuine losses
- **Check:** Calibration sweep: τ = 0.13 gives the best calibration score (30/46) but loses 5 genuine matches. τ = 0.105 gives 28/46 with 0 lost.
- **Decision:** 0.105, because most requests are genuine and the brief penalises rejecting them. Held out: 15/20, rejecting 3 of 4 absent requests and losing 3 tiny objects. Shipped it with that trade-off stated.

### 16. Verifying the agent's own test can fail, safely this time
- **Check:** Copied `clipsearch/` and `tests/` to a temporary folder, disabled the rejection branch there, and ran `tests/test_reject.py`: `test_absent_object_is_not_found_with_exact_format` failed.
- **Decision:** Kept the test. The working tree was never modified, which fixes the cp2 lesson (entry 11).

## Checkpoint 4

### 17. Run the frozen system on the final requests before changing anything
- **Instruction:** "Analyze the task given for checkpoint 4 and build out the POA", then "Phase 1".
- **Check:** `git diff --quiet HEAD -- clipsearch main.py` passed against `cp3`. The frozen cp3 code was run on all 24 requests and saved to `results/cp3_frozen_on_cp4/`. Q21–Q24 were labelled afterwards at 0.5–1 s steps.
- **Decision:** Frozen cp3 scores 17/24. The two new misses come from the parser, not the model:
  - Q21 was rejected because "dark clothes" was taken as the main object;
  - Q24 had its reference garbled into "the someone … has arrived there".

### 18. Generic parser rules, validated on queries I wrote before evaluating
- **Check:** Added three rules: a leading "After/Before X," clause, perfect-tense reference tails, and clothing treated as a detail. Before evaluating, I wrote and labelled six event-order queries of my own (E01–E06).
- **Decision:**
  - Public requests: 19/24, with nothing lost; calibration unchanged at 28/46.
  - E01–E06: 3/6. The misses are reported, not tuned away.
  - Checked on a temporary copy with the cp3 `temporal.py`/`reject.py`: the new tests fail there.
  - The agent's Phase 1 note said "cyclist first appears at about 29 s". A 0.5 s grid showed 32.5 s, and NOTES was corrected.

### 19. Agent's proposed bottleneck rejected by the profile
- **Check:** The agent's plan named multi-threaded decoding as the likely indexing bottleneck, at about a third of the build. I asked for GPU-synchronized stage timers and a benchmark harness first.
  The timers showed decoding is 7.2 of 47.7 s, and PyAV threading was already enabled. Text encoding, by contrast, was 94 % of warm latency, at 1–3 encoder calls per request.
- **Decision:** Changed the improvement to one text-encoder call per request. Recorded as the accepted/changed/rejected suggestion in REPORT.md section 6.

### 20. Verifying the improvement changes nothing but latency
- **Check:** Compared the batched and unbatched paths on all 76 queries I hold: there were 0 answer differences, embeddings differed by at most 1.6e-4 and scores by at most 1e-4.
  Ran the full benchmark (same device, queries, inputs and resolution) plus a same-session re-run of the old path as a control.
- **Decision:** Shipped it.
  - Warm median 33.4 → 20.5 ms; p95 52.5 → 29.5 ms.
  - The control reproduced 33.4 / 52.7 ms.
  - The agent's 17 ms estimate was wrong; the measured figure is reported.

### 21. Separate-collection check
- **Check:** Copied the tracked files and renamed the four MP4s into another folder. Ran both commands with five new requests, including an absent one and an empty one, on CUDA and on CPU.
- **Decision:** Both ran without edits, and CPU matched GPU. The empty request returned a low-score FOUND, so it now returns NOT_FOUND, with a test. The public answers are unchanged.

