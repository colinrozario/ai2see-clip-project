# Checkpoint 4 report: repeated search

**System.** `python main.py index --videos videos --out index` samples every video at 2 fps by PTS and splits each frame into 11 square views (full frame plus overlapping tiles). It encodes them with OpenCLIP SigLIP2 ViT-B/16 and stores fp16 embeddings; a view that has not changed reuses its previous embedding.

`python main.py search --index index --queries queries.json --out answers.json` handles each request in five steps:
1. Parse it: before/after clauses, a leading "After X, …" clause, and the main object.
2. Encode all of the request's texts in **one** text-encoder call.
3. Score every frame. For event order, keep only the frames on the requested side of the reference event's episode.
4. Return the best frame.
5. Answer `NOT_FOUND` if the main object scores below 0.105 at that frame.

The CLI is the same as at cp1–cp3; new queries and new videos work without source edits (section 5).

## 1. Results on all 24 public requests

Labels are hand-made from the footage (`experiments/dev_labels.json`); `main.py` never reads them.

| | frozen cp3 | **cp4** |
|---|---|---|
| Correct (FOUND in window, or NOT_FOUND when absent) | 17/24 | **19/24** |
| New event-order requests Q21–Q24 | 2/4 | **4/4** |
| False matches / genuine matches lost | 1 / 3 | 1 / 3 |

Per request: `results/cp4/comparison.md`. Contact sheet: `results/cp4/contact_sheet.jpg`. Each FOUND frame for Q21–Q24 was checked against the footage:
- Q21: the pedestrian left of the red SUV, V2 @ 51.5.
- Q22: the coach in front of the lift, V2 @ 19.5. The cyclist first appears at 32.5.
- Q23: the customer upright with the bag on her shoulder at the table, V4 @ 52.0. She bent over it from 26 to 35.5.
- Q24: the dark-clothed man walking left toward the drinks table, V3 @ 54.5. The light-blue person had arrived at about 43.

The gains come from three generic parser rules (NOTES C4.2), none of which mentions a task object:
- a leading relation clause is parsed;
- perfect-tense reference tails ("has arrived there") are stripped;
- clothing is treated as a detail, not the object for rejection.

On six event-order queries of my own (E01–E06), written before evaluation and not tuned on, the system gets 3/6. The misses are reported in C4.2.

## 2. Measurements: baseline vs final

Conditions were identical: RTX 2050 4 GB (CUDA), the same 24 public requests (SHA-256 recorded), the same four MP4s, and the same resolution policy (2 fps, 11 views, 960×540 decode). Both runs used `scripts/benchmark.py`, and the full results are in `results/cp4_bench/{baseline,final}.json`.

| Metric | Baseline | Final |
|---|---|---|
| Indexed frames | 480 | 480 |
| Index build (fresh process, median of 3) | 47.7 s | 44.9 s (noise; same code, identical embeddings SHA-256) |
| On-disk index size | 8.14 MB | 8.14 MB |
| Cold start: fresh process → first answer (median of 3) | 17.0 s | 17.3 s (imports 5.4 s, model load 10.6 s) |
| **Warm latency per request, median** | **33.4 ms** | **20.5 ms (−39 %)** |
| **Warm latency per request, p95** | **52.5 ms** | **29.5 ms (−44 %)** |
| GPU memory peak | 1,450 MB | 1,461 MB |

**Warm method**
- One process: one untimed warm-up pass over all 24 requests, then 5 timed passes, giving 120 timings.
- Each request is timed on its own, with `torch.cuda.synchronize()` before every clock read.
- Each timing includes text feature extraction, scoring, the event-order mask and the NOT_FOUND verification.

**Caching**
- Model weights come from the local Hugging Face disk cache, and the OS file cache is not flushed.
- The system has no query or answer cache: every timed request re-encodes its text.
- Answers were identical across all passes.

**Control:** re-running the old path on the final code in the same session gave 33.4 / 52.7 ms.

## 3. Bottleneck and the one improvement

Profiling the baseline:
- Text encoding was **94 %** of warm latency (31.6 of 33.4 ms); scanning 480 × 11 views takes under 2 ms.
- Each encoder call costs about 16 ms on this GPU, which is mostly launch overhead.
- A request made 1–3 calls (main text, rejection phrase, each event reference), so latency stepped 17 → 34 → 51 ms.

**Change:** `Searcher.answer()` lists every text a request needs from the parse alone, then encodes them in one batch (`Encoder.encode_queries`). The batch is kept only for that request.

Encoder calls fell from 45 to 24; the three-call requests went from about 51 to about 29 ms.

**Evidence-quality trade-off:** none measurable.
- Batched fp16 arithmetic shifts query embeddings by at most 1.6 × 10⁻⁴ and reported scores by at most 1 × 10⁻⁴.
- All 76 queries I hold (24 public, plus D/P/N/E) give the same status, video and timestamp on both paths.
- The cost is 11 MB of GPU memory.

## 4. Two timestamped failure analyses

**Q07 "small red fire hydrant on grass at the edge of a parking lot": a genuine match rejected at V2 @ 48.0 s.**
- Retrieval is right: V2 @ 48.0 is in the labelled window and shows the hydrant on the grass behind the parked cars, left of centre.
- The NOT_FOUND check scores the phrase "small red fire hydrant" at only **0.085**, below τ = 0.105. Meanwhile "parking lot" scores 0.162 on the same frame.
- Cause: the hydrant is about 15 px tall at 1080p, about 7 px in the 960×540 decode, so a few pixels inside the smallest 256 px tile.
- The rule assumes the main object occupies a resolvable part of some view. My calibration set (C3.5) had no object this small, so τ was not exposed to it.
- What would fix it: a finer tile level, or a size-aware threshold, both re-validated on held-out data. A higher-resolution crop around the retrieval peak would add cost only to rejected requests.

**Q16 "bright yellow school bus driving past the parked cars": a false match at V2 @ 22.0 s.**
- The returned frame shows the white-and-blue coach leaving the lot. There is no yellow bus anywhere in the collection.
- Main-object evidence at 22.0 s is **0.109**, just above τ.
- Probing the same frame shows why:

  | Phrase | Score at V2 @ 22.0 |
  |---|---|
  | "bright yellow school bus" | 0.109 |
  | "white bus" (the truth) | 0.114 |
  | "yellow bus" | 0.105 |
  | "school bus" | 0.133 |

- The embedding is dominated by the noun "bus", and the colour moves it by less than the gap between τ and the evidence. A wrong colour on a present object category is the hardest near-miss for a single-vector image–text score.
- What would fix it: an explicit attribute check, such as colour histograms inside the best-matching view, or contrastive prompts ("yellow bus" vs "white bus"). These were not added at cp4, because only the one measured improvement was in scope.

## 5. Repeated search on a separate collection

A copy of the tracked repository files was tested with the four MP4s renamed (`lobby_cam.mp4`, `lot_7.mp4`, `gym-east.mp4`, `hall_04.mp4`) in another folder, and five new requests. One was empty and one was absent ("a giraffe…").
- Both commands ran without source edits: index 43 s, 480 frames.
- The video IDs came from the file stems.
- The absent request returned NOT_FOUND, and the empty request now does too.
- `--device cpu` gave the same answers as CUDA (median 725 ms per request on CPU).

No answer, label or hash from the public set is stored in the code.

## 6. A suggestion I accepted, changed or rejected

**Rejected: the agent's first choice of improvement, multi-threaded decoding.**
- The coding agent's Checkpoint 4 plan named decoding as the leading bottleneck. It estimated decoding at about a third of the 42 s build and proposed PyAV threading.
- I required a profile first. The GPU-synchronized stage timers show decoding is **7.2 s of 47.7 s**, and `video.py` already sets `thread_type="AUTO"`, so the proposed gain did not exist.
- The profile instead showed text encoding at 94 % of the repeated-search cost, so the improvement was **changed** to batched text encoding.
- The agent's latency estimate for that change, about 17 ms, was also wrong: the measured result is 20.5 ms, because a larger batch is not free. I report the measured figure.

At cp3 I similarly **rejected** the agent's first rejection rule, the "weakest-word" test. It passed calibration (22/32) but scored 10/20 held out, and is kept only for the record (NOTES C3.3–C3.4).

The full instruction → check → decision log is in `AGENT_LOG.md`.
