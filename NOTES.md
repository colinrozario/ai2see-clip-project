# Notes — Checkpoint 1: Find the moment

## 1. Pipeline

```
MP4 ──PyAV decode (all frames, PTS kept)──► uniform 2 fps grid ──► 11 square views / frame ──► image encoder
                                                                                     │
                                                    index/: embeddings.npy (fp16) + frames.json + manifest.json
query ──lead-in strip──► before/after parser ──► prompt-ensembled text embedding ──► cosine vs every view
      ──► view aggregation ──► temporal smoothing ──► (optional) temporal mask ──► argmax ──► answers.json
```

## 2. Sampling strategy (requirement 1)

- **Uniform 2 fps by presentation timestamp (PTS).** Every frame is decoded once. The first frame whose
  PTS is at or after each grid point 0, 0.5, 1.0, ... s is kept. `time_s = (pts - stream.start_time) * time_base`,
  so timestamps are relative to the supplied MP4 even with a non-zero start PTS or variable frame rate.
  Both clips are constant 30 fps, start at PTS 0 and have 1800 frames. The kept frames are exact source
  frames (every 15th), so `time_s` is an exact frame time, not a rounded guess.
- **Why 2 fps.** These are fixed surveillance cameras. The content that matters (people, vehicles)
  changes over seconds, and the shortest target events last only a few seconds (the bus is in the
  foreground for about 5 s, a person crosses a doorway in about 1–2 s). 2 fps gives each such event
  several samples, so smoothing has something to average. It costs 120 frames per minute of video.
  Ablation on the same index (keeping every k-th frame): 2 fps and 1 fps both reach 11/14 on the dev set;
  **0.5 fps drops to 10/14**, because Q02's bus-in-foreground window falls between samples. 2 fps keeps
  a safety margin for shorter events in unseen clips at small cost. Indexing time scales linearly with fps.
- **Not used: shot or scene-change sampling.** With a static camera there are no shots, and frame
  differencing mostly fires on lighting flicker and compression noise. A uniform grid is simpler and
  easy to reason about.

## 3. Model choice and multi-view crops

Small objects are the main failure risk. A 1920×1080 frame shrunk to a 256 px input leaves a cyclist about 10 px tall.
The default OpenCLIP preprocessing also **center-crops**, which silently drops the left and right 22 % of a 16:9 frame.
So every frame is encoded as **11 square views**: the letterboxed full frame (nothing cropped), 2 full-height squares, and 8 half-height
tiles (2×4, overlapping). The layout comes from the frame geometry only and is the same for every query.
Frames are decoded straight to the resolution the smallest tile needs (1080p → 960×540 for 256 px tiles).
Each embedding agrees with the full-resolution one at cosine 0.994 on average (min 0.962), dev results are identical, and indexing is about 25 % faster.

Frame score = `0.5·cos(full view) + 0.5·max over all views`. Pure `max` lets one tile win on a fragment and is noisier.
Pure `full` loses small objects. The mixed score had the best dev-set separation.

### Experiment table

Dev set: the 5 task queries plus 10 extra dev queries with hand-labelled windows (`experiments/`).
`hits` counts queries whose top-1 frame falls inside a labelled window.
`sep` is the mean over queries of (best in-window score − best out-of-window score) / std; higher is better.
Unless stated otherwise: 2 fps, 1 s smoothing, temporal parser on, `mean_full_max` aggregation. Embedding time is for 240 frames × 11 views on the RTX 2050.

| Model (OpenCLIP) | Weights | hits /15 | sep | median per-query sep | embed time |
|---|---|---|---|---|---|
| ViT-B-32 | laion2b_s34b_b79k | 11 | +1.11¹ | +1.21 | 4.6 s |
| ViT-B-16 | dfn2b | 11 | +0.83 | +0.89 | n/a² |
| PE-Core-B-16 | meta | 11 | +0.82¹ | +0.86 | 18.2 s |
| **ViT-B-16-SigLIP2-256** | **webli** | **11** | +0.84 | +1.09 | 17.9 s (9.4 s with view reuse) |
| ViT-L-16-SigLIP2-256 | webli | 11 | +1.07¹ | n/a | 665 s² (does not fit the 4 GB GPU well) |

¹ measured on the first 14 queries (before D10 was added). ² measured while another job was using the GPU.

**Every model ties on hits.** The same queries fail everywhere: D03, D04 and D09 (one specific person in a crowded room) and D10 ("a bus far away in the background").
The 15-query dev set cannot separate the models, so the choice rests on the per-query evidence plus prior knowledge:

- SigLIP2 B/16 wins clearly on the queries about **small or far objects and people in open scenes**: Q05 (+2.43 vs +1.21 for B/32), D07 lone pedestrian (+2.18 vs +0.64), D10 far bus (−0.68 vs −2.01).
  MEVA-style unseen cameras are mostly wide outdoor views with small people, which is the case that matters for the hidden test.
- ViT-B-32 does better on large, obvious vehicles (D01 bus, D02 cyclist) and is 4× faster to embed. It remains available via `--model ViT-B-32 --pretrained laion2b_s34b_b79k`.
- Published zero-shot results also favour SigLIP2 B/16 (ImageNet zero-shot top-1 more than 10 points higher than B/32 laion2b), and its 16 px patches suit small objects better than 32 px patches.
- ViT-L/16 SigLIP2 does not fit the 4 GB GPU well (embedding was about 37× slower) and added no hits. Rejected on efficiency.

**Decision:** `ViT-B-16-SigLIP2-256` / `webli`, 11 views, `mean_full_max`, 2 fps.

### Other ablations (SigLIP2 B/16 unless noted)

| Change | Result | Decision |
|---|---|---|
| Views: full only / full + 2 large squares / all 11 | 11 / 11 / 11 hits; sep +0.77 / +0.82 / +0.87 | Keep 11 views: best separation, insurance for small objects |
| Aggregation: full / max / mean_full_max | Ties on hits with the parser on. `max` is less stable across models (L/16: 9/15), and without the parser `max` loses Q05 | `mean_full_max` |
| Sampling: 2 / 1 / 0.5 fps (every k-th indexed frame) | 11 / 11 / 10 hits (0.5 fps loses Q02's bus window) | 2 fps |
| Decode at 960×540 instead of 1080p | Per-view cosine to full-res 0.994 mean, identical results | Kept (about 25 % faster) |
| **View reuse** for unchanged views (threshold 0.05 / 0.1 / 0.2) | Encodes 60 % / 50 % / 40 % of views; cosine to no-reuse 0.997 / 0.996 / 0.994; same 11 hits | Kept, at 0.1 |
| Background-residual score (weights 0.25–1.0) | No gain; at 1.0 loses Q02 | Rejected (flag kept, default off) |
| Score ensemble SigLIP2 + B/32 (z-scored, B/32 weight 0.25 / 0.5) | 11/15, identical hits | Rejected: double the cost, no gain |

**View reuse** works because these are fixed cameras. Each view keeps the 16×16 thumbnail of the version that was last *encoded*. A new frame's view is re-encoded only
if some thumbnail block changed by more than 0.1 (normalised units). Otherwise it reuses the stored embedding. Comparing against the last encoded version,
not the previous frame, means slow drift still accumulates and triggers a re-encode. Embedding work halves (1332 of 2640 views encoded). Measured cost:
the worst-affected view (V2 at 13.5 s, as the bus starts entering a tile) has cosine 0.949 to its recomputed embedding, and it is re-encoded one sample (0.5 s) later.

## 4. Before/after questions (Q05)

`clipsearch/temporal.py` splits "X after/before Y [is gone | arrives | ...]" into a main clause and reference entities.
Each reference entity is located as its peak **episode** in each video. That is the contiguous run around the peak whose smoothed score stays
above `median + 0.3·(peak − median)`. Only frames after the end (or before the start) of that episode are then searched.
Videos where the reference entity is clearly absent are excluded. If the mask empties, the constraint is dropped, so it can only narrow the search, never make it fail.
For Q05 the parser finds the bus episode at 13.0–22.5 s and the bicycle episode at 29.0–36.0 s in V2. V1 is excluded because neither entity is present. The search then runs over V2 from 36.5 s onward.

## 5. Weak or surprising result: Q05 is pulled towards the bus it should exclude

**Observation.** Without the temporal parser, under max-view aggregation, Q05's top frame is **V2 @ 17.0 s**: the bus is in shot.
The question explicitly asks for the moment *after* the bus is gone. ViT-B-32 also misses Q05 without the parser (top frame V2 @ 17.5 s).

**Explanation (testable).** A contrastive text encoder treats the query roughly as a bag of visual concepts. It has no notion of order or negation,
so the nouns in the reference clause ("bus", "bicycle") raise the score of exactly the frames the question rules out.

**Tests run** (SigLIP2 B/16, V2 frames):
1. *Correlation.* The per-frame score of the full Q05 text correlates with the score of "the bus" at **r = +0.67**.
   For the main clause alone ("a pedestrian walking left across the foreground") it is **r = +0.24**. The reference clause injects the bus signal.
2. *Ablation.* Scoring only the main clause moves the top-3 to V2 @ 51.5 / 56.5 / 52.0 s, all frames with a lone pedestrian after the bus.
   With the parser (main clause + mask), Q05 is correct for every model tested, ViT-B-32 included.
3. *Falsifiable prediction for unseen data.* Any "A after B" query whose B is visually salient will drift towards B's frames without the parser.
   Swapping B for an absent object should remove the drift.

**Still not handled:** the direction "walking **left**". Single-frame embeddings cannot see direction. The chosen frame is correct
because the only pedestrian in that window happens to walk left. A motion check (optical flow or a tracked person's centroid over
±1 s) is the planned next step.

Second observation (Q02): the score is nearly flat from 15 s to 21 s (0.185–0.202), and the top frame (19 s) shows the bus crossing
in the middle distance, not at its closest point (about 15–16 s, when it is cut by the left frame edge). Hypothesis: the encoder prefers a
*complete* bus over a closer but truncated one, and "foreground" carries almost no weight. Test: score "a bus partially out of frame" against
"a whole bus" on the 14–20 s frames.

## 6. Known limitations

- No motion or direction understanding (left/right, towards/away). It is single-frame retrieval plus temporal smoothing.
- Fine-grained descriptions of one person among many (clothing plus action) are weak for every model tried (D03, D04, D09).
- `status` is always `FOUND`. There is no abstention yet, because raw cosine scores are not calibrated across queries.
- The temporal parser covers before/after/until/once with common arrive/leave phrasings. Other temporal language is searched as plain text.

## 7. Measurements (requirement 4), submitted configuration

| Item | Value |
|---|---|
| Model / weights | OpenCLIP `ViT-B-16-SigLIP2-256`, pretrained `webli` (HF Hub `timm/ViT-B-16-SigLIP2-256`), open_clip_torch 4.3.0 |
| Device | CUDA, NVIDIA GeForce RTX 2050 (4 GB), fp16 autocast. CPU fallback verified (see below) |
| Frames processed | 3,600 decoded (2 × 1,800); **240 sampled** (2 × 120 at 2 fps); 2,640 views, of which **1,332 encoded** (the rest reused) |
| Index size on disk | **4.07 MB** (`embeddings.npy` 4.06 MB fp16 [240, 11, 768] + `frames.json` 13 kB + `manifest.json` 2 kB) |
| Indexing time | **27.3 s** end to end for 2 min of video (model load 10.7 s, decode + preprocess about 7 s, embedding 9.4 s); V1 8.7 s, V2 7.1 s |
| Search process load | about 17 s (model weights; the index itself loads in < 0.1 s) |
| Warm query latency | **median 51–58 ms, max 153–175 ms** per query (2 runs, CUDA, after one warm-up). Temporal queries cost the most (3 text encodes) |
| CPU run | Index built with `--device cpu` (without view reuse, while another job held the GPU): 661 s. Search median 249 ms per query. Answers identical to the GPU run |

**Reproducibility checks run:**
- `index` and `search` were run as separate processes.
- The videos were copied under different names (`lobby_cam.mp4`, `X9.mp4`) to another folder and indexed on CPU. The same 5 moments came back under the new IDs.
  GPU-fp16 and CPU-fp32 embeddings agree at cosine ≥ 0.9997.
- An unseen query file ("a school bus in a parking lot", "Find a TV screen on a wall.", "Show the parking lot before the bus arrives.")
  returned plausible frames. The before-query landed at 12.5 s, just before the bus enters at about 13.5 s.
- `scripts/check_answers.py` passes, and `pytest` passes 7/7.

---

# Checkpoint 2: four videos, 13 queries

## C2.1 Frozen baseline (run before any code change)

The cp1 code (tag `cp1`, `9261131`) was run unchanged on V1–V4 with all 13 queries. Results are in `results/cp1_baseline/`:
`answers.json`, `contact_sheet.jpg`, and `ranked.json` (top-5 distinct moments per query, gap 2 s).
Index: 480 frames, 8.14 MB, 48.1 s total; warm query latency median 45 ms.

Windows for Q06–Q13 were labelled *after* that run, from full-resolution crops of the footage (`experiments/dev_labels.json`; never read by `main.py`).

| Q | Baseline answer | Labelled window | Result | Rank of first correct frame |
|---|---|---|---|---|
| Q01–Q05 | unchanged from cp1 | as cp1 | 5/5 hit | 1 |
| Q06 camouflage backpack on black bench | V1 @ 31.0 | V1 all | hit | 1 |
| Q07 red fire hydrant on grass | V2 @ 48.0 | V2 0–13, 21–60 (bus occludes) | hit | 1 |
| Q08 silver drink dispensers by bleachers | V3 @ 47.0 | V3 all | hit | 1 |
| Q09 orange snack packets near lockers | V4 @ 51.0 | V4 all | hit | 1 |
| Q10 red top, left of the whole chair block | V3 @ 8.5 | V3 0–13 | hit | 1 |
| Q11 black jacket, green shoes, bun, bending over bag | V4 @ 33.0 | V4 26–35.5 | hit | 1 |
| Q12 light blue, reaching toward the drinks | V3 @ 47.5 | V3 43–46, 51–54.5 | **miss** (stands at table, not reaching) | 6 |
| Q13 blue shirt getting up from chair behind snack table | V4 @ 9.0 | V4 9.5–10.5 | **miss** (still seated) | 5 |

Baseline total: 11/13. Both misses are *momentary actions*. The right person and place are found, but at the wrong instant.

## C2.2 Investigated miss: Q13 "getting up from the chair"

**Footage (full-resolution crops of V4 at 0.5 s steps).** The woman in the blue shirt sits behind the snack table from 0 to about 9 s. She starts to rise at 9.0–9.5 s and is standing at 10.0–10.5 s. The transition lasts about 1 s, which is only 2–3 samples at 2 fps.

**Why the baseline returns 9.0 s (still seated):**
1. *The encoder sees the state, not the transition.* Raw Q13 scores in V4 sit on a plateau of 0.150–0.156 for every seated frame from 0 to 8.5 s.
   They peak at 0.161 for both 9.0 s (seated, leaning) and 9.5 s (rising), then drop to 0.146 once she stands.
   "Getting up" adds almost nothing beyond "person in blue at the chair behind the table".
2. *Temporal smoothing tips the near-tie the wrong way.* The final score averages each frame with its ±0.5 s neighbours.
   9.5 s is next to the low standing frame at 10.0 s, while 9.0 s is next to the seated plateau, so smoothing ranks 9.0 s first (0.1600 vs 0.1584).
   **Counterfactual check:** with smoothing off, the top frame becomes V4 @ 9.5 s (0.1608 vs 0.1607), which is correct, but only by 0.0001.
   Smoothing favours long static plateaus, and that is the opposite of what an action query needs.
3. *A signal the baseline ignores.* The view that best matches the query (tile `s2_11`, the woman's chair) has **zero** embedding change from 6.5 to 8.5 s (view reuse: nothing moved),
   and 0.016–0.021 change per step from 9.0 to 10.5 s. The transition stands out clearly in how much that view changes, but not in how well it matches the text.

**Prediction for the planned change:** an *action-aware change term*. For queries with an action or transition verb (getting up, reaching, bending, picking up, ...), add a bonus proportional to
how much the best-matching view's embedding changes between consecutive samples, and do not let smoothing average across the change.
- Q13 should move from 9.0 s into 9.5–10.5 s by a clear margin (not 0.0001).
- Q12 should move from 47.5 s towards an arm-moving moment (44–45 s or 53–54 s). This is less certain, because the person also moves while standing at the table.
- Static queries (Q01–Q04, Q06–Q09) contain no action verb, so they should be unchanged.
- Q05 (walking) and Q11 (bending) are action queries and could shift, but their current windows are long, so they should stay correct.
- Cost: computed from the stored embeddings at search time, with no re-indexing and no extra memory beyond one [N, V] array.

## C2.3 Change and evaluation: action-aware re-scoring

**What changed** (`clipsearch/action.py`; wired into `Searcher.ranked`; CLI, index format and outputs unchanged):
- A query is an *action query* if it contains a momentary-action verb phrase (getting up, reaching, bending, picking up, ...).
  Continuous locomotion such as walking is excluded on purpose. Of the 23 evaluation queries, only Q11, Q12 and Q13 are flagged.
  Deviation from the C2.2 prediction: walking was excluded while building the change, so Q05 is not an action query.
  A walk lasts the whole episode, so a change bonus would only pull the answer toward any other motion. The verb list also matches only the verb forms of "lift" (lifting, lifts, lifted), so the noun in "boom lift" (D05) is not flagged.
- For action queries, each frame's score is `raw + w · std(raw) · motion / p95(motion)`, computed within each video.
  `motion` is `1 − cos` between the query's best-matching view and the same view one sample (0.5 s) earlier, so it is computed from the stored embeddings.
  The usual 1-s smoothing is skipped for these queries. Defaults: `w = 1.0`, lag 0.5 s.
- Every other query goes through exactly the cp1 code path.

**Results** (same 4-video index; `experiments/dev_eval.py`, `experiments/action_ablation.py`):

| Variant | Hits (13 task + 10 dev) | Q11 | Q12 | Q13 |
|---|---|---|---|---|
| baseline (cp1) | 17/23 | ✓ 33.0 | ✗ 47.5 | ✗ 9.0 |
| no smoothing only | 18/23 | ✓ 33.0 | ✗ 47.5 | ✓ 9.5 |
| bonus, then smoothing | 17/23 | ✓ 27.5 | ✗ 47.5 | ✗ 9.0 |
| **bonus, no smoothing (shipped)** | **19/23** | ✓ 27.5 | ✓ 53.5 | ✓ 9.5 |
| control: motion of *any* view, not the query's view | 18/23 | ✓ 33.0 | ✗ 47.5 | ✓ 9.5 |
| control: no action-verb gate (all queries) | 19/23 | ✓ 27.5 | ✓ 53.5 | ✓ 9.5 |

- Both parts are needed: the bonus does nothing if smoothing averages it away, and dropping smoothing alone fixes only Q13.
- The bonus has to be **query-specific**. Motion anywhere in the frame (the "any view" control) does not fix Q12, because other people walk across the gym.
- **The gate is a safety choice, not a measured gain.** Without it, hits stay at 19/23, but 15 of the 20 non-action answers move to different frames.
  Separation also drops on near-miss queries (Q08 +0.25→+0.05 sd, Q10 +0.13→+0.07, D07 +2.39→+1.02). With the gate, those answers stay exactly as they were.

Sensitivity of the weight and lag:

| lag \ w | 0.5 | 1.0 | 2.0 |
|---|---|---|---|
| 0.5 s | Q13 only | Q12 + Q13 | Q12 + Q13 |
| 1.0 s | Q13 only | Q13 only | neither |
| 2.0 s | Q13 only | Q13 only | not run |

Q13 is fixed in 5 of the 6 settings run. Q12 needs the 0.5 s lag: the reach lasts about a second, so a longer look-back compares two moments that are both inside the movement.

**The prediction checked against the result:**
- Q13 moved into the window (9.5 s), as predicted.
  However, the predicted "clear margin" did **not** happen overall: the runner-up is 9.0 s, the onset frame directly before the labelled window.
  Measured against frames outside the event (best other: V4 @ 51.5), the margin is 0.0033, against −0.0017 before.
- Q12 moved to 53.5 s, as predicted, though with less confidence.
  More telling, 6 of its top 8 frames are now inside a labelled reaching window, against 1 of 8 before.
  Its margin over the best wrong frame is still tiny (+0.0002, the old 47.5 s answer), so **Q12's fix is fragile**.
- Q01–Q10 (non-action) are unchanged: identical scores and ranks for every top-5 frame (`results/cp2/evidence_comparison.json`).
- Q11 changed from 33.0 to 27.5 s and is still correct; both frames show her bent over the bag.
  Its margin fell slightly (+0.54 → +0.47 sd).
- Each new answer was checked on full-resolution crops of the original footage:
  - Q11 @ 27.5: bent over the bag.
  - Q12 @ 53.5: arm extended over the drinks table. The old answer, 47.5, shows him standing with his hands at his body.
  - Q13 @ 9.5: half-risen from the chair.

**Same ranked evidence before and after:**
- `results/cp2/evidence_comparison.jpg` shows the top 5 before and the top 5 after for Q11–Q13.
  Each tile shows the query's best-matching view enlarged, the full frame, and both scores and ranks. Borders are green or red against the dev labels.
- `results/cp2/evidence_comparison.json` scores the same frames under both configurations for all 13 queries.
- Raw top-5 lists are in `results/cp1_baseline/ranked.json` and `results/cp2/ranked.json`.

## C2.4 Regressions and cost

**Regressions:**
- None on Q01–Q05: the answers are identical to cp1 on the 2-video index and on the 4-video index.
- Non-action queries take the unchanged code path, so they cannot regress by construction, and this was verified frame by frame.
- The only answer that moved without being wrong before is Q11 (33.0 → 27.5 s). It is still inside the window, with a smaller margin.
- CPU and CUDA produce the same 13 answers.

**Cost** (`experiments/measure_cost.py`, same process, configurations interleaved, 5 repeats × 13 queries, RTX 2050):

| | before | after |
|---|---|---|
| Indexing | 42.5 s for 4 videos (model load 11.2 s, embed 17.1 s); 2419 of 5280 views encoded | unchanged: the indexer was not modified |
| Index size | 8.14 MB | unchanged |
| Warm query latency, median, all queries | 22.7 ms | 22.4 ms |
| Warm query latency, median, action queries | 23.3 ms | 22.9 ms |
| Extra search memory | — | 3.8 KB per action query (two [N] float32 arrays) |
| Peak process RSS | 2636 MB | 2636 MB (no measurable change) |
| CPU warm latency, median | — | 395 ms |

The latency difference is within measurement noise. The term costs one gather and one dot product over [N, D], which is negligible next to text encoding.

## C2.5 Automated test for the investigated failure

`tests/test_action.py` (5 tests; no model, index or footage needed; runs in well under a second once imports are loaded) rebuilds the Q13 failure synthetically.
It uses the measured score pattern: a seated plateau, a tie between 9.0 and 9.5 s, and a drop once she stands.
The chair view's embedding changes only while she rises.
- `test_baseline_reproduces_the_q13_miss`: with the action term off (cp1), the answer is 9.0 s, outside the window.
- `test_action_term_finds_the_rising_frame`: with it on, the answer falls in 9.5–10.5 s.
- `test_static_query_is_unchanged`: a query without an action verb gets bit-identical scores.
- `test_action_gate`: reach, bend and get-up queries are flagged. "Boom lift" (noun) and "walking" are not.
- `test_no_motion_no_bonus`: a static view gets zero bonus.

**Check that the test can fail:** with the action weight forced to 0, `test_action_term_finds_the_rising_frame` fails and the other four pass. Full suite: 12 passed.

---

# Checkpoint 3: rejecting requests with no matching evidence

## C3.1 Frozen baseline and labels

The cp2 system (code unchanged since `48f976e`) was run on all 20 queries before any change. Results are in `results/cp2_baseline/` (`answers.json`, `ranked.json`, `contact_sheet.jpg`).
Q01–Q13 give exactly the same answers as at cp2. The baseline answers FOUND for every query.

Q14–Q20 were labelled afterwards from the original footage. Each video was checked frame by frame at 2 s or finer steps, with full-resolution crops where needed:

| Q | Request | Labelled truth | Evidence for the label | Baseline | Correct? |
|---|---|---|---|---|---|
| Q14 | cyclist on the gym floor | **absent** | No bicycle in V3 at any time; the only cyclist in the archive is outdoors (V2) | V3 @ 50.0, a man walking | ✗ false match |
| Q15 | small sign on a slim black pole, waiting room | V1, whole video | Pole sign beside the left wall, never occluded (a second one at the back) | V1 @ 51.5 | ✓ |
| Q16 | **yellow school** bus past parked cars | **absent** (wrong detail) | The only bus is the white coach in V2 | V2 @ 22.0, the white coach | ✗ false match |
| Q17 | light handbag on a black bench beside a seated person in a light top | V1, whole video | Beige bag beside the woman in the light hoodie, present 0–60 s | V1 @ 25.0 | ✓ |
| Q18 | person in a **yellow motorcycle helmet**, locker hallway | **absent** | No helmet seen. An HSV scan of every sampled V4 frame finds only one saturated-yellow region, a static 3×70 px strip on a door frame | V4 @ 59.5 | ✗ false match |
| Q19 | exchange across the snack table, customer in dark sunglasses reaching toward the seller | V4 51.0–52.5 | The sunglasses customer and the seller reach across the table to each other at 51–52.5 s | V4 @ 54.0, after the exchange | ✗ wrong moment |
| Q20 | **red bicycle** by the pink bench | **absent** (wrong detail) | Pink bench present, no bicycle anywhere in V1 | V1 @ 33.0 | ✗ false match |

**Frozen baseline: 15/20 correct.** That is 4 false matches (Q14, Q16, Q18, Q20) and 1 genuine request answered at the wrong moment (Q19).

**Why a fixed score threshold cannot work.** The four absent requests score 0.125–0.154. Genuine matches go as low as 0.115 (Q06) and 0.127 (Q15).
Every threshold that rejects Q20 also rejects Q06.

## C3.2 Calibration set (kept apart from the 20 evaluation queries)

All tuning uses only the calibration set below. **Q01–Q20 are never used to choose a rule or a threshold**; they are the held-out evaluation.

- **Present (10):** D01–D10 (`experiments/dev_queries.json`, labelled at cp1).
- **Absent or wrong detail (12):** N01–N12 (`experiments/calib_negatives.json`), written for this checkpoint and checked against the footage:
  - absent objects or events: dog, police car, basketball shot, wheelchair, motorcycle, ladder;
  - one wrong detail: green hydrant, red-jacket person bending, red bus, green bench, orange-shirt person reaching, yellow-shirt person getting up.

The baseline answers FOUND for all 12. Their scores, 0.080–0.175, overlap the genuine range, and the hardest ones return the closest real thing:
- N05 "motorcycle" returns the cyclist;
- N09 "red bus" returns the white coach;
- N08 "red jacket" returns the black-jacket person bending over the bag.

This overlap is what the rejection rule has to handle.

## C3.3 Rejection rule and how it was selected (calibration set only)

**Calibration set (final).** 32 queries, all written by me and labelled from the footage; none of Q01–Q20 is used.
- With evidence (20): D01–D10, plus P01–P10 (`experiments/calib_positives.json`: static objects and people, checked on the footage).
  15 of these 20 are located correctly by retrieval. The other 5 are retrieval misses (D03, D04, D09, D10, P07), which are wrong whether or not they are rejected.
- Absent or wrong detail (12): N01–N12.

**Candidate signals measured** (`experiments/rejection_signals.py`). On calibration, "AUC" is how well a signal ranks the 15 correctly located genuine queries above the 12 absent ones (1.0 = perfect):

| Signal | Separation (AUC) | Why it fails / works |
|---|---|---|
| final score (`top`) | overlaps | Absent requests score 0.080–0.175 (N04 0.175, N06 0.171), genuine ones from 0.136. A near-match still matches the scene. |
| SigLIP sigmoid probability of the best view | overlaps | Above 0.9 for 9 of the 12 absent requests: the scene and most of the words do match. |
| z-score of the top frame within the collection | overlaps | Absent 1.5–2.4, genuine 1.4–3.9. |
| colour swap (rank of the named colour among 12) | partial | Catches every wrong-colour negative, but also rejects genuine small objects: P01 red beanie ranks 7th, P10 white car 7th, P03 brown suitcase 5th. |
| **weakest-word test, at the frame's best view** | **0.82** | **Chosen.** |
| weakest word on the aggregated frame score / full view only / best of top-5 frames | 0.82 / 0.71 / 0.63 | No better; the best-view form has the cleanest gap. |
| weakest word normalised by text shift, or relative to the collection | 0.57–0.64 | Worse. Static objects get no credit relative to a collection in which they are always present. |

**The rule** (`clipsearch/reject.py`):
1. Take the frame retrieval would return, and its view that best matches the request.
2. For every content word *w*, compute `delta(w) = cos(view, request) − cos(view, request without w)`.
   If the frame shows *w*, deleting it makes the fit worse (delta ≥ 0). If the frame fits better *without* *w*, it does not show *w*.
3. Return **NOT_FOUND if min_w delta(w) < −0.012**, otherwise the usual FOUND answer.
   For before/after requests, only the main clause is tested.

The rule is generic: no word lists of objects, and no per-query tuning. The stop-word list holds only function words.

**Threshold.** Sweep on calibration:

| τ | −0.030 | −0.020 | −0.016 | −0.013 | **−0.012** | −0.011 | −0.010 | −0.006 | 0 |
|---|---|---|---|---|---|---|---|---|---|
| correct / 32 | 16 | 17 | 20 | 21 | **22** | 21 | 19 | 19 | 17 |
| absent requests rejected / 12 | 1 | 3 | 6 | 7 | **8** | 8 | 8 | 10 | 12 |
| genuine matches lost / 15 | 0 | 1 | 1 | 1 | **1** | 2 | 4 | 6 | 10 |

−0.012 is the midpoint of the gap between the lowest kept genuine query (P04, −0.0114) and the highest rejected absent one (N12, −0.0127). It is the best point on the sweep.
- **Calibration result:** 22/32 correct (baseline 15/32): 8 of 12 false matches rejected, and 1 of 15 genuine matches lost.
  The lost one is P10 "a white car parked next to the grass": its best view fits better without "white", even though white cars are present.
- **Still accepted:** N03 basketball, N05 motorcycle (returns the cyclist), N06 ladder, N10 green bench. Each of these requests describes a scene that is otherwise present, so no single word is clearly contradicted.

**The threshold was fixed at −0.012 before the 20 evaluation queries were scored.**

## C3.4 Held-out result of the first rule: a negative result

The rule fixed in C3.3 (τ = −0.012) was run once on Q01–Q20 (`experiments/reject_eval.py --set eval`, saved to `results/cp3_reject_eval.json`):

| | correct / 20 | false matches rejected / 4 | genuine matches lost / 15 |
|---|---|---|---|
| cp2 baseline (no rejection) | **15** | 0 | 0 |
| weakest-word rule | 10 | 1 (Q20) | **6** (Q06, Q07, Q08, Q11, Q12, Q17) |

**It does not generalise, and no threshold would rescue it.** On the evaluation set, the weakest-word values of genuine requests (down to −0.028, Q06) overlap the absent ones (−0.009 to −0.026).
Every τ that rejects anything loses Q06 first.

**Why.** The weakest words of the lost genuine requests are small details:
- "camouflage-pattern" (a backpack about 60 px wide);
- "red" for a hydrant about 15 px wide;
- "green" for shoes;
- "drink" for small dispensers;
- "top" for a seated woman's top.

At the 256 px view resolution, SigLIP does not resolve these, so deleting the word makes the text fit *better* even though the detail is really there.
This is the same effect as the one calibration loss: P10, a white car, and the red beanie of P01, which only just passed.

The calibration set was unrepresentative. Its absent requests changed the *main* object or its colour, and its genuine requests rarely named small parts, whereas the evaluation requests are rich in small-part details.
Query length is **not** the cause: among the genuine evaluation queries, the correlation between the number of content words and the weakest-word value is −0.04.

Decision: the rule is kept in the code (`clipsearch/reject.py`) for the record but **disabled by default** (`REJECT_DEFAULT = None`), so `main.py` still produces the cp2 answers.

## C3.5 Second rule: main-object test (designed after C3.4, calibration only)

**What changed in the method, and why.** C3.4 showed that small details (shoe colour, a pattern, a tiny hydrant's colour) cannot be verified at 256 px, so testing every word rejects genuine requests.
The four absent evaluation-style cases in the brief's description ("absent objects or events", "near-matches with incorrect details") suggested testing only the thing the request is *about*.
The new rule tests only the request's **main object** and ignores the details.

**Calibration set enlarged before choosing the rule**, so that it looks like the official requests: long, detail-rich genuine requests and long absent requests.
- P11–P18: genuine, with small details such as striped track pants, ripped jeans, drink cans and a newspaper.
- N13–N18: absent, such as a wheelchair, a green pickup truck, a child with a red balloon, pizza boxes, a cowboy hat, a guitar.

All 14 were checked on the baseline's answer frames, and labels were added. Calibration is now 46 queries: 28 with evidence (23 located by retrieval) and 18 absent.

**Rule** (`clipsearch/reject.py`):
1. A small rule-based chunker extracts the main object phrase: the first noun phrase. If the subject is a generic person ("a person", "someone", "a man"), it takes what that person wears, carries, rides, pushes or holds.
   Body parts are ignored. Requests about a generic person with nothing worn or carried have **no main object and are never rejected**.
   Examples (from calibration): "orange boom lift", "dark blue folding chairs", "black backpack", "white cowboy hat", "none" for "a man in a dark coat reading a newspaper…".
2. Score that phrase on its own against the views of the frame retrieval would return: `evidence = max_v cos(view_v, phrase)`.
3. Return **NOT_FOUND if evidence < 0.105**.

**Signals compared for step 2** (calibration, the 19 genuine vs 12 absent queries that have a main object; "AUC" = how well the signal ranks genuine above absent, 1.0 = perfect):
- phrase cosine at the returned frame: AUC 0.76;
- maximum within ±2 s: 0.75;
- maximum over the returned video: 0.73;
- z-score against the collection or the other videos: 0.64–0.69;
- colour-swap check on the phrase: no usable gap. A white car is out-ranked by grey (−0.025) and a dark blue bag by black (−0.024), while the absent cases score −0.011 to −0.033.

The plain phrase cosine at the returned frame was kept.

**Threshold.** Sweep on calibration (46 queries):

| τ | 0.090 | 0.100 | **0.105** | 0.110 | 0.120 | 0.130 |
|---|---|---|---|---|---|---|
| correct | 26 | 28 | **28** | 26 | 28 | 30 |
| absent rejected / 18 | 3 | 5 | **5** | 5 | 8 | 12 |
| genuine lost / 23 | 0 | 0 | **0** | 2 | 3 | 5 |

0.105 is the midpoint between the highest rejected absent case (0.0995, red balloon) and the lowest genuine one (0.1088, orange boom lift).
τ = 0.13 scores 2 more on calibration, but it loses 5 genuine matches. Two things decided against it:
- Most real requests are genuine (16 of the 20 evaluation requests, and every earlier checkpoint's request).
- The brief stresses that rejecting genuine requests costs positive-retrieval points.

So the operating point is chosen for **zero genuine losses on calibration**, not for the maximum calibration score.

Calibration result: 28/46 correct (baseline 23/46): 5 of 18 false matches rejected, 0 genuine matches lost.

**Known blind spots, accepted before evaluation:**
- Absent *details* on a present object are not caught, for example "large red bus" when the bus is white (N09), or "a person in a red jacket" (N08).
- Absent things done by a generic person are not caught either (N03, N13).

**τ = 0.105 was fixed before the 20 evaluation queries were scored with this rule.** The evaluation queries were seen once before, in C3.4, which is why C3.5 is reported as a second, post-hoc design.

## C3.6 Held-out result of the main-object rule

Run once on Q01–Q20 (`experiments/reject_eval.py --set eval`, saved to `results/cp3_object_eval.json`):

| | correct / 20 | false matches rejected / 4 | genuine matches lost / 15 | other |
|---|---|---|---|---|
| cp2 baseline (no rejection) | 15 | 0 | 0 | Q19 answered at the wrong moment |
| weakest-word rule (C3.3) | 10 | 1 | 6 | |
| **main-object rule (C3.5)** | **15** | **3** (Q14 cyclist 0.091, Q18 helmet 0.045, Q20 red bicycle 0.086) | **3** (Q06 camouflage backpack 0.0996, Q07 small red fire hydrant 0.085, Q08 silver drink dispensers 0.069) | Q19 rejected (0.096); it was a wrong-moment answer either way, so the count does not change |

**Not caught:** Q16 "bright yellow school bus" (0.109). The white coach is a bus, so the phrase still fits. This is the known near-match blind spot written down in C3.5 before evaluation.

**Genuine matches lost, and why.** All three are small objects inside a busy view:
- the hydrant is about 15 px wide in a 1080p frame;
- the dispensers sit on a table far from the camera;
- the backpack sits on a bench among people.

The finest stored view is a 540 px tile resized to 256 px, so a 15 px object becomes about 7 px. The phrase alone scores as low as truly absent objects.
On the evaluation set, genuine small objects (0.069–0.0996) and absent objects (0.045–0.109) overlap, so no threshold separates them.
Calibration had no genuine object that small; its smallest, the drink cans at 0.109, sat just above the threshold. The calibration set under-represented tiny objects.

## C3.7 Shipped cp3 system: summary

**Rejection rule, briefly.**
1. Extract the request's main object: its first noun phrase, or what a generic person wears, carries or rides.
2. Score that short phrase alone against the views of the frame retrieval would return.
3. Below 0.105, answer `{"id", "status": "NOT_FOUND"}`; otherwise keep the cp2 FOUND answer unchanged.

**How it was selected.**
- On my own calibration set of 46 queries (28 with evidence, 18 absent or wrong-detail), never on Q01–Q20.
- Six signals were compared, and the phrase score at the returned frame separated best.
- The threshold is the midpoint of the calibration gap, chosen so that no genuine match is lost.
- The first design (weakest-word test) was evaluated on the held-out set, failed (10/20), and was replaced. That run and its analysis are kept (C3.3–C3.4).

**Baseline vs cp3 on all 20 requests** (`results/cp3/comparison.md`):
- correct: 15 → 15;
- false matches: 4 → 1. Q14, Q18 and Q20 were rejected; Q16, the yellow school bus, still matches the white coach;
- genuine matches lost: 3 (Q06, Q07, Q08), all very small objects;
- Q19 (wrong moment before) becomes NOT_FOUND, which is still incorrect.

**Calibration vs held-out.**
- Calibration (the set the threshold was tuned on): 23 → 28 of 46, with 0 genuine matches lost.
- Held-out: 15 → 15 of 20, with 3 genuine matches lost.

The gap comes from object size: the held-out requests include smaller genuine objects than any in the calibration set (C3.6).

**Visible evidence check.** Every FOUND answer in `results/cp3/contact_sheet.jpg` was checked on the original frames; they are the cp2 answers, verified in C2.3 and C3.1.
For the three genuine requests that were lost, the object *is* visible at the baseline frame, so these are true losses, not label errors:
- the camouflage backpack on the bench (V1 @ 31);
- the red hydrant at the grass edge (V2 @ 48);
- the silver dispensers on the table (V3 @ 47).

For the three rejected absent requests, the whole video was checked (C3.1): there is no bicycle in V3, no helmet in V4 (confirmed by the colour scan), and no bicycle in V1.

**Cost** (`results/cp3/cost.json`; same process, interleaved, 5 repeats × 20 requests, RTX 2050):
- warm latency, median: 18.5 → 33.9 ms per request, for one extra short text encoding;
- index: unchanged, with no re-indexing;
- memory: unchanged apart from one phrase vector.

**Test.** `tests/test_reject.py` covers:
- main-object extraction, including the generic-person and body-part cases;
- the exact NOT_FOUND format;
- FOUND being preserved when there is no main object, or when rejection is disabled.

Checked on a temporary copy of the code: with the rejection branch disabled, `test_absent_object_is_not_found_with_exact_format` fails.

---

# Checkpoint 4: final requests, repeated search

## C4.1 Frozen cp3 system on all 24 requests, and labels for Q21–Q24

The cp3 code (tag `cp3`, `e8fc51e`, unchanged) was run on all 24 public requests before any change: `results/cp3_frozen_on_cp4/answers.json`.
Q21–Q24 were then labelled from the original footage, at 0.5–1 s steps with full-resolution crops:

| Q | Request (short) | Labelled window | Evidence | Frozen cp3 | Correct? |
|---|---|---|---|---|---|
| Q21 | pedestrian in dark clothes, left of the red SUV on the same driveway | V2 46–60 | From 46 s the pedestrian is at the SUV's left edge and walks left along the driveway until the end (the same person as Q05) | NOT_FOUND | ✗ wrongly rejected: main object read as "dark clothes" |
| Q22 | bus crossing in front of the orange lift, before the cyclist appears | V2 18–21.5 | The coach covers the lift from 18 to 21.5 s; the cyclist first appears at 32.5 s (checked at 0.5 s steps in C4.2) | V2 @ 19.5 | ✓ |
| Q23 | after bending over a black bag, the customer upright with the bag on the shoulder at the snack table | V4 37–60 | Bends over the bag 26–35.5 s, lifts it at 36.5 s, then stands at the table with it on her shoulder until the end. A strict reading of "upright **again**" would be 37–40 s | V4 @ 49.0 | ✓ (with the lenient window; the parser ignored the leading "After …" clause) |
| Q24 | dark-clothed person walking left across the gym toward the drinks table, after someone in light blue has arrived there | V3 45–55.5 | The light-blue person reaches the drinks table at about 43 s; the dark-clothed man walks left from the right side and arrives at about 56 s | V4 @ 59.0 | ✗ wrong video: the reference phrase was garbled ("the someone in light blue has arrived there") and anchored in V4 |

**Frozen cp3 on all 24: 17/24 correct.** That is the 15/20 from cp3, plus Q22 and Q23.

Parser findings from the frozen run, all generic and fixable without per-query rules:
- A leading "After/Before X, Y" clause is not recognised (Q23). As a result the cp3 main-object chunker returns "After", and the action gate fires on the reference clause's "bending".
- The state tail "has arrived (there)" is not stripped, and "the" is wrongly prefixed to "someone" (Q24).
- Clothing ("dark clothes") is taken as the main object of a generic person (Q21). C3.4 already showed that clothing colour is a detail the views cannot resolve.

## C4.2 Event-order and parser fixes

All three fixes are generic rules about phrasing; none mentions an object, video or time from the task.

1. **Leading relation clause.** "After/Before X, Y" at the start of a sentence is now parsed like "Y after/before X". A reference that starts with a gerund ("bending down over a black bag") becomes an event of a person ("a person bending down over a black bag"). Before this, the cp3 chunker took "After" as the main object, and the action gate fired on the *reference's* verb.
2. **Reference clean-up.** Perfect-tense state tails ("has arrived (there)", "has appeared", "has entered") are stripped, and arrival still anchors on the episode start. Pronoun-like subjects ("someone", "somebody") no longer get "the" prefixed.
3. **Clothing is a detail.** For a generic person, clothing ("dark clothes", "a red coat", "dark-clothed") is no longer the main object that the rejection test checks. Clothing colour cannot be resolved in the views (C3.4), so it must not decide NOT_FOUND. Accessories that can really be absent (helmets, bags, umbrellas) remain testable.

**Validation set.** Before evaluating the fixes, I wrote six event-order queries of my own (E01–E06, `experiments/event_queries.json`) and labelled them from the footage. I did not tune anything on them afterwards.

| Set | frozen cp3 | after the fixes |
|---|---|---|
| 24 public requests | 17/24 | **19/24** (Q21 and Q24 fixed; Q23 stays correct, 49 → 52 s; nothing lost) |
| Calibration D/P/N (46) | 28/46 | 28/46 (unchanged: the rejection threshold and its calibration behaviour are untouched) |
| Own event queries E01–E06 | n/a | 3/6 |

The three E misses show the limits of the episode logic, which uses only per-frame image–text scores:
- **E01** "cyclist … after the bus has left": V2 @ 32. The bus constraint is right (after 23 s), but the cyclist first appears at 32.5 s, so the answer is half a second early. The 1 s smoothing pulls the peak towards the entry.
- **E04** "someone in light blue at the drinks table before the person in dark clothes arrives there": the generic reference "person in dark clothes" passes the presence test in V1, V2 and V4, where people in dark clothes do appear, but fails it in V3, where the figure is small. So the right video is excluded.
- **E06** "Before getting up from her chair, the woman … seated": the reference episode for "getting up" covers the whole seated period (0–9 s), because a seated and a rising person score alike. "Before" therefore leaves nothing in V4.

These are recorded as known limitations; they are not tuned away.

Tests (`tests/test_temporal.py`, `tests/test_reject.py`) cover:
- the leading clause, the perfect-tense tail and arrival anchor, "someone" without "the", a leading comma clause with no relation;
- clothing versus accessories.

Run on a temporary copy with the cp3 `temporal.py`/`reject.py`, the 4 new tests fail and the other 18 pass. Full suite: 22 passed.
Answers: `results/cp4_parser/answers.json`.

## C4.3 Measurement harness and baseline

`scripts/benchmark.py --label baseline` → `results/cp4_bench/baseline.json`.

**Setup**
- Code: the cp4 parser code; the only change is GPU-synchronized stage timers added to the indexer.
- Hardware: RTX 2050 4 GB (CUDA), Windows 11, Python 3.13, torch 2.11.
- Queries: all 24 public requests (`queries.json`; SHA-256 recorded).
- Videos and resolution: V1–V4; 2 fps; 11 views per frame; decoded at 960×540 for 256 px views.

**How each number is taken**
- **Index:** `main.py index` in a fresh process, 3 runs, median reported.
- **Cold start:** a fresh process per run, 3 runs. Covers imports, index load, model load and the first answer.
- **Warm:**
  - one process; one untimed warm-up pass, then 5 timed passes × 24 requests = 120 timings;
  - each request is timed on its own, with `torch.cuda.synchronize()` before every clock read;
  - every timing includes text encoding (feature extraction), scoring, the event-order constraint and the rejection check.

**Caching**
- The model weights come from the local Hugging Face disk cache.
- The OS file cache is not flushed between runs.
- The system has no query-embedding or answer cache, so every timed request re-encodes its text.
- Answers were identical in every pass, and identical to `results/cp4_parser/answers.json`.

| Metric | Baseline |
|---|---|
| Indexed frames | 480, 5,280 views; 2,419 encoded, the rest reused as unchanged |
| Index build, process wall time (median of 3) | 47.7 s (45.0–54.2) |
| … model load / decode / view preprocessing / embedding | 12.7 / 7.2 / 3.6 / 16.4 s (rest: interpreter, imports, writing) |
| On-disk size | 8.14 MB; the embeddings are bit-identical across all 3 builds and to `index/` |
| Cold start to first answer (median of 3) | 17.0 s: imports 5.4, model load 10.6, index load 0.03, first query 0.27 |
| Warm latency per request, median / p95 | **33.4 / 52.5 ms** (120 timings; min 16.8, max 55.3) |
| … of which text encoding, median | **31.6 ms (≈ 94 %)** |
| GPU memory peak (warm) | 1,450 MB |

**Profile of the warm search**
- Each call to the text encoder costs about 15–17 ms, whatever the number of prompts in it, because the GPU sits mostly idle between small kernels.
- A request makes 1 to 3 separate calls:
  - the main text (4 prompt templates);
  - the main-object phrase, for rejection;
  - one call per event-order reference.
- So latency steps with the number of calls: 1 call ≈ 17 ms; 2 calls ≈ 34 ms (most requests); 3 calls ≈ 51 ms (Q05, Q22, Q23, which are the p95).
- Scanning 480 × 11 views is under 2 ms.

## C4.4 One bottleneck, one measured improvement: one text-encoder call per request

**Bottleneck** (C4.3): text encoding is about 94 % of warm latency. Each request made 1–3 separate encoder calls:
- the main text;
- the main-object phrase used for rejection;
- one call per event-order reference.

**Change**
- `Encoder.encode_queries()` encodes all of a request's texts, each with the same 4 prompt templates, in a single forward pass.
- `Searcher.answer()` lists those texts from the parse alone, encodes them once, and uses the result for that request only.
- Nothing is cached across requests: the per-request dictionary is cleared in a `finally` block. A test checks this.
- `Searcher(batch_text=False)` restores the cp3 path, and `benchmark.py --no-batch-text` uses it for the A/B runs.

**Same conditions as the baseline:**
- device: RTX 2050;
- queries: the 24 public requests (same SHA-256);
- inputs: the same four MP4s;
- resolution policy: unchanged (2 fps, 11 views, 960×540 decode);
- procedure: the same `scripts/benchmark.py` settings (3 index runs, 3 cold runs, 1 warm-up + 5 timed passes).

| Metric | Baseline | Final | Change |
|---|---|---|---|
| Indexed frames | 480 | 480 | — |
| Index build, process wall time (median of 3) | 47.7 s | 44.9 s | run-to-run noise: indexing code unchanged, embeddings SHA-256 identical |
| On-disk size | 8.14 MB | 8.14 MB | — |
| Cold start to first answer (median of 3) | 17.0 s | 17.3 s | noise: dominated by imports 5.4 s and model load 10.6 s |
| Warm latency, **median** | **33.4 ms** | **20.5 ms** | **−39 %** |
| Warm latency, **p95** | **52.5 ms** | **29.5 ms** | **−44 %** |
| Warm max | 55.3 ms | 32.4 ms | |
| Text-encoder calls (24 requests) | 45 | 24 | one per request |
| GPU memory peak | 1,450 MB | 1,461 MB | +11 MB (larger text batch) |

- The biggest gains are on the requests that made 3 calls: Q05 52.9 → 29.6 ms, Q22 51.2 → 29.4, Q23 50.8 → 29.0. A 1-call request such as Q04 is unchanged (17.3 → 17.2).
- The saving is smaller than my estimate of about 17 ms. A batched call is not free: 8 prompts take about 20 ms and 12 prompts about 29 ms, against about 16 ms for 4. So the encoder is only partly launch-bound on this GPU.
- **Control:** `baseline_rerun.json` re-ran the old path (`--no-batch-text`) on the final code in the same session and gave 33.4 / 52.7 ms. The gain is therefore not GPU clock or thermal drift.

**Trade-off in evidence quality**
- Batching changes the fp16 arithmetic slightly: query embeddings differ by at most 1.6 × 10⁻⁴ (on unit vectors), and reported scores by at most 1 × 10⁻⁴ at 4 decimals.
- All 76 queries I have (24 public, D01–D10, P01–P18, N01–N18, E01–E06) give the same status, video and timestamp on both paths.
- So the improvement costs no evidence quality on any query I have. It is a pure latency gain at +11 MB of GPU memory.

**Not chosen:**
- Decode threading: PyAV already decodes with `thread_type="AUTO"`, and decoding is 7 s of the 45 s build.
- Cold-start model loading (10.6 s): this would need a text-only model load or a serialized model, so a larger change with more risk.

Both are recorded as the next steps.

## C4.5 Final checks

**Final answers**
- `answers.json` = `results/cp4/answers.json`, which is identical to the answers recorded by the final benchmark.
- Supporting files: contact sheet, top-5 ranked evidence, and `results/cp4/comparison.md`.
- The FOUND frames for Q21–Q24 were checked visually on the sheet.

**Separate collection, no source edits**
- Setup: a copy of the tracked files, with the four MP4s renamed (`lobby_cam`, `lot_7`, `gym-east`, `hall_04`) in another folder, and five new requests:
  - "after the bus is gone";
  - "Before the cyclist appears, …";
  - a corridor snack table;
  - "a giraffe next to the bleachers";
  - an empty string.
- Result:
  - `main.py index` and `main.py search` ran unchanged;
  - video IDs came from the file stems;
  - the giraffe request returned NOT_FOUND;
  - the others returned plausible moments (lot_7 @ 52.0, lot_7 @ 19.5, hall_04 @ 49.5);
  - `--device cpu` gave the same answers (725 ms median per request).
- The empty request returned a low-score FOUND. It now returns NOT_FOUND, with a test; the public answers are unchanged.

**Report:** `REPORT.md`, at most two pages, holds the measurements, the improvement, two timestamped failure analyses (Q07 V2 @ 48.0, Q16 V2 @ 22.0), the separate-collection check, and the accepted/changed/rejected suggestion.
