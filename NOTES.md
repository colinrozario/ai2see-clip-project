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

### Experiment table (dev set: 5 task queries + 9 extra dev queries with hand-labelled windows)

`hits` = top-1 inside a labelled window. `sep` = mean over queries of (best in-window score − best out-of-window score) / std. Higher is better.
All runs: 2 fps, smoothing 1 s, temporal parser on. Embedding time is on the RTX 2050, 240 frames × 11 views.

| Model (OpenCLIP) | Weights | agg=full | agg=max | agg=mean_full_max | embed time |
|---|---|---|---|---|---|
| ViT-B-32 | laion2b_s34b_b79k | 11/14 | 11/14 | 11/14 | 4.6 s |
| PE-Core-B-16 | meta | 11/14 | 11/14 | 11/14 | 18.2 s |
| **ViT-B-16-SigLIP2-256** | **webli** | 11/14 (sep +0.77) | 11/14 | **11/14 (sep +0.87)** | 17.9 s |
| ViT-L-16-SigLIP2-256 | webli | _pending_ | | | |

The same 3 dev queries fail for every model: D03, D04 and D09, fine-grained descriptions of one moving person in a
crowded room ("a woman in pink striped leggings walking"). These need person-level, motion-aware evidence. That is a known
limitation, see §6.

**Tried and rejected:** a "background-residual" score that adds `cos(q, e − mean_video(e))` to emphasise what moves in a fixed-camera view.
Over weights 0.25–1.0 it never added a hit, and at weight 1.0 it lost Q02. It is kept behind a flag (`resid`, default 0) as a recorded negative result.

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

## 7. Measurements (requirement 4)

_Filled from `index/manifest.json` and the search log of the final configuration. See the README "Results" table._
