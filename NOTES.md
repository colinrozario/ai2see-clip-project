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
