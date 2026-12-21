# AI2SEE: natural-language search over a video archive

Index a folder of silent videos once. Then answer natural-language questions with the single
strongest frame: `video_id` + `time_s` (seconds from the start of that MP4).

**Checkpoint 4 result (current):** 4 videos and 24 public requests, including event-order requests ("…before the cyclist appears",
"After bending down over a black bag, …"). **19/24** correct against my footage labels, up from 17/24 for the frozen cp3 system;
all four new requests are right. Repeated search is **39 % faster** (warm median 33.4 → 20.5 ms, p95 52.5 → 29.5 ms on an RTX 2050), with identical answers.
The two-page report, with measurements, failure analyses and the suggestion I changed, is [`REPORT.md`](REPORT.md).
Earlier checkpoints are reproducible from tags `cp1`, `cp2` and `cp3`.
Generated code documentation (architecture, index format, scoring, temporal parser) is in [`docs/overview.md`](docs/overview.md).

![contact sheet](contact_sheet.jpg)

## Setup

Python 3.10+ (developed on Python 3.13, Windows 11, RTX 2050 4 GB; also runs on CPU).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# 1) torch: pick ONE
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only

# 2) everything else (pinned)
pip install -r requirements.txt
```

The first run downloads the model weights from the Hugging Face Hub (about 1.5 GB) into the
standard HF cache. No credentials are needed.

## Usage (from the repository root)

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

- Every video file in `--videos` is indexed. Its ID is the file name stem (`V1.mp4` → `V1`).
- `search` only reads the index directory and the query file. It never touches the videos, so a second
  process (or machine) can query an index built elsewhere.
- Input: a JSON array of `{"id", "text"}`. Output: a JSON array with exactly one item per input, in input order:

```json
[{"id": "Q03", "status": "FOUND", "video_id": "V2", "time_s": 34.0, "score": 0.1801},
 {"id": "Q18", "status": "NOT_FOUND"}]
```

- `--device auto|cuda|cpu` (default `auto`: CUDA when available).
- Experiment flags (defaults are the submitted configuration): `index --model --pretrained --fps --views --reuse-thr`.

### Score

`score` is the ranking score of the returned frame. It is a cosine similarity between the query's text embedding and the frame's
image embeddings: `0.5·cos(full frame) + 0.5·max over the 11 views`, averaged with its 1-second moving average.
For a momentary-action query (see Method step 7) it is the unsmoothed score plus the action bonus.
It is useful for **ranking within one query**. It is **not** a calibrated probability, and values from different queries
are not directly comparable. Typical matches with SigLIP2 score about 0.15–0.20.

## Method (summary)

1. **Sampling:** every frame is decoded once (PyAV/FFmpeg). Frames are kept on a uniform **2 fps** grid by presentation timestamp,
   so `time_s` is exact relative to the supplied MP4.
2. **Multi-view crops:** each frame becomes 11 square views (the letterboxed full frame + 2 large + 8 small overlapping tiles), so
   small objects such as a cyclist or a distant pedestrian stay visible to a 256 px encoder, and nothing at the edges of a 16:9 frame is cropped away.
3. **Encoder:** OpenCLIP `ViT-B-16-SigLIP2-256` / `webli`, fp16 on GPU. The index stores L2-normalised fp16 embeddings.
   Because the cameras are fixed, a view whose pixels have not changed since it was last encoded reuses that embedding (about 50 % of views skipped).
4. **Query:** imperative lead-ins ("Find", "Show") are removed, then 4 generic prompt templates are averaged.
5. **Before/after:** "X after Y is gone" / "X before Y arrives" is split. Y's peak episode in each video is located, and X is
   searched only on the correct side of it (details in NOTES §4).
6. **Pick:** temporally smoothed scores (1 s window, never across videos). The argmax over the whole collection is returned.
7. **Momentary actions (cp2):** if the query contains an action verb such as getting up, reaching or bending (`clipsearch/action.py`),
   smoothing is skipped. Each frame also gets a bonus for how much the query's best-matching view changed since the previous
   sample, scaled to the query's own score spread. Only stored embeddings are used, so the index format is unchanged (details in NOTES C2.2–C2.3).
8. **NOT_FOUND (cp3):** the request's main object is extracted with a small rule-based chunker. That is the first noun phrase or, for a generic
   person, what they wear, carry, ride or hold, e.g. "bright yellow motorcycle helmet". The phrase alone is then scored against the views of the frame that would be
   returned. Below 0.105 the answer is `{"id", "status": "NOT_FOUND"}`. Requests without a main object ("someone reaching…") are never
   rejected. The threshold was chosen on 46 of my own calibration queries, never on the evaluation requests (NOTES C3.5, `clipsearch/reject.py`).
   Clothing ("dark clothes") counts as a detail, never as the object to reject on (cp4). An empty request returns NOT_FOUND.
9. **Event order (cp4):** a leading clause ("After bending down over a black bag, show …") is parsed like a trailing one. A reference event
   written as a gerund is scored as "a person bending down …", and "has arrived there" anchors on the start of the reference episode (NOTES C4.2).
10. **One text-encoder call per request (cp4):** the main text, the rejection phrase and any event references are encoded together
    in one batch, used for that request only. This is the cp4 measured improvement (NOTES C4.4, `REPORT.md` §3).

## Results and measurements

### Checkpoint 4 (24 requests, event order, repeated search)

| | Frozen cp3 system | cp4 (current) |
|---|---|---|
| Answers | [`results/cp3_frozen_on_cp4/answers.json`](results/cp3_frozen_on_cp4/answers.json) | [`answers.json`](answers.json) = [`results/cp4/answers.json`](results/cp4/answers.json) |
| Correct (my labels) | 17/24 | 19/24 (Q21–Q24 all correct) |
| Indexed frames / index size | 480 / 8.14 MB | 480 / 8.14 MB |
| Index build (fresh process, median of 3) | 47.7 s | 44.9 s (same indexing code) |
| Cold start to first answer (median of 3) | 17.0 s | 17.3 s |
| Warm latency per request, median / p95 | 33.4 / 52.5 ms | **20.5 / 29.5 ms** |

Measured with `scripts/benchmark.py` on the same device, the same requests, inputs and resolution: 1 untimed warm-up pass, then 5 timed passes,
each request timed on its own after `torch.cuda.synchronize()`. There is no query or answer cache. Raw data is in [`results/cp4_bench/`](results/cp4_bench/).
The latency that `main.py search` prints is a single pass with a minimal warm-up, so it reads higher than these figures.
Per-request table: [`results/cp4/comparison.md`](results/cp4/comparison.md).

### Checkpoint 3 (20 requests, NOT_FOUND)

| | Frozen cp2 system | cp3 (current) |
|---|---|---|
| Answers | [`results/cp2_baseline/answers.json`](results/cp2_baseline/answers.json) | [`answers.json`](answers.json) = [`results/cp3/answers.json`](results/cp3/answers.json) |
| Contact sheet | [`results/cp2_baseline/contact_sheet.jpg`](results/cp2_baseline/contact_sheet.jpg) | [`results/cp3/contact_sheet.jpg`](results/cp3/contact_sheet.jpg) |
| Correct (FOUND in a labelled window, or NOT_FOUND when absent) | 15/20 | 15/20 |
| False matches (FOUND on an absent request) | 4 | 1 (Q16 yellow school bus) |
| Genuine matches lost | – | 3 (Q06 backpack, Q07 small hydrant, Q08 drink dispensers) |
| Calibration set (46 own queries, used for tuning) | 23/46 | 28/46: 5 of 18 absent rejected, 0 genuine lost |
| Warm query latency (CUDA, median) | 18.5 ms | 33.9 ms (one extra short text encoding) |

Per-request table: [`results/cp3/comparison.md`](results/cp3/comparison.md).

### Checkpoint 2 (13 requests)

Both result sets are committed: the frozen cp1 code on the cp2 data, and the cp2 code.

| | Frozen cp1 baseline | cp2 (current) |
|---|---|---|
| Answers | [`results/cp1_baseline/answers.json`](results/cp1_baseline/answers.json) | [`answers.json`](answers.json) = [`results/cp2/answers.json`](results/cp2/answers.json) |
| Contact sheet | [`results/cp1_baseline/contact_sheet.jpg`](results/cp1_baseline/contact_sheet.jpg) | [`results/cp2/contact_sheet.jpg`](results/cp2/contact_sheet.jpg) |
| Top-5 ranked evidence | [`results/cp1_baseline/ranked.json`](results/cp1_baseline/ranked.json) | [`results/cp2/ranked.json`](results/cp2/ranked.json) |
| Correct (hand-labelled windows) | 11/13 task, 17/23 incl. dev queries | 13/13 task, 19/23 incl. dev queries |

The same ranked evidence frames before and after the change, scored under both configurations:
[`results/cp2/evidence_comparison.jpg`](results/cp2/evidence_comparison.jpg) (Q11–Q13) and
[`results/cp2/evidence_comparison.json`](results/cp2/evidence_comparison.json) (all 13 queries).

| Query | cp1 baseline | cp2 | Evidence at the cp2 frame |
|---|---|---|---|
| Q01 indoor waiting area with rows of benches | V1 @ 45.5 | V1 @ 45.5 | Waiting room, rows of black benches |
| Q02 large white bus through the parking lot | V2 @ 19.0 | V2 @ 19.0 | Coach bus crossing the lot |
| Q03 someone riding a bicycle between parked cars | V2 @ 34.0 | V2 @ 34.0 | Cyclist between the parked cars |
| Q04 person seated on a pink or red bench near a window | V1 @ 35.0 | V1 @ 35.0 | Person seated on the pink bench by the windows |
| Q05 pedestrian walking left after the bus and bicycle are gone | V2 @ 51.5 | V2 @ 51.5 | Lone pedestrian; bus and cyclist have left |
| Q06 camouflage backpack on a black bench | V1 @ 31.0 | V1 @ 31.0 | Camo backpack on the bench |
| Q07 red fire hydrant on the grass | V2 @ 48.0 | V2 @ 48.0 | Hydrant at the grass edge |
| Q08 silver drink dispensers by the bleachers | V3 @ 47.0 | V3 @ 47.0 | Dispensers on the table by the bleachers |
| Q09 orange snack packets near the lockers | V4 @ 51.0 | V4 @ 51.0 | Snack table by the lockers |
| Q10 red top, left of the block of chairs | V3 @ 8.5 | V3 @ 8.5 | Person in red left of the chairs |
| Q11 black jacket, green shoes, bun, bending over a bag | V4 @ 33.0 ✓ | V4 @ 27.5 ✓ | Bent over the bag |
| Q12 light blue, reaching toward the drinks | V3 @ 47.5 ✗ | **V3 @ 53.5 ✓** | Arm extended over the drinks table |
| Q13 blue shirt getting up from the chair | V4 @ 9.0 ✗ | **V4 @ 9.5 ✓** | Half-risen from the chair |

| Measurement (4 videos, cp2) | Value |
|---|---|
| Model / weights | OpenCLIP `ViT-B-16-SigLIP2-256` / `webli` |
| Device | CUDA, RTX 2050 4 GB, fp16 (CPU gives identical answers) |
| Frames | 7,200 decoded, 480 sampled, 5,280 views (2,419 encoded, rest reused) |
| Index size | 8.14 MB (unchanged by cp2) |
| Indexing time | 42.5 s for 4 min of video (incl. 11.2 s model load) |
| Warm query latency | median about 22 ms (CUDA; the same with and without the action term), about 395 ms (CPU) |
| Peak process memory during search | about 2.6 GB (unchanged by cp2) |

Details, ablations and the failure analyses are in NOTES (cp1: §3–§7; cp2: C2.1–C2.5).

## Verification

```bash
python scripts/check_answers.py --queries queries.json --answers answers.json --index index   # format contract
python scripts/contact_sheet.py --answers answers.json --queries queries.json --videos videos --out contact_sheet.jpg
python -m pytest -q tests                                                                     # parser, cp2 Q13, cp3 rejection, cp4 batching tests
python scripts/benchmark.py --label final                                                     # cp4 index / cold / warm measurements
python scripts/benchmark.py --label baseline_rerun --no-batch-text                            # same, cp3 text-encoding path (A/B)
python experiments/reject_eval.py index --set calib --sweep                                   # cp3 calibration + threshold sweep
python experiments/reject_eval.py index --set eval                                            # cp3 held-out evaluation
python experiments/compare_results.py results/cp2_baseline/answers.json answers.json         # per-request comparison
python experiments/dev_eval.py index --action 0,1                                            # dev-set ablation: cp1 vs cp2
python experiments/action_ablation.py index                                                   # cp2 component ablation
python experiments/measure_cost.py index                                                      # cp2 latency / memory
python scripts/ranked_evidence.py --index index --queries queries.json --out ranked.json      # top-5 evidence per query
python scripts/compare_evidence.py --index index --queries queries.json --videos videos --ids Q11,Q12,Q13 --out cmp.jpg
```

`experiments/dev_labels.json` holds hand-made time windows for the 24 task queries, the 10 dev queries, the cp3 calibration queries (P01–P18 present, N01–N18 absent; an empty list means "should be NOT_FOUND") and my cp4 event-order queries E01–E06. Q06–Q13, Q14–Q20 and Q21–Q24 were labelled after the frozen baseline runs. **It is used only
by `experiments/dev_eval.py` for experiments and is never read by `main.py` or `clipsearch/`.**

## Repository layout

| Path | Purpose |
|---|---|
| `main.py` | CLI (`index`, `search`) |
| `clipsearch/video.py` | Video discovery, PTS-preserving 2 fps sampling |
| `clipsearch/views.py` | Multi-view crop layout |
| `clipsearch/model.py` | OpenCLIP encoder wrapper, on-device preprocessing, prompt ensembling |
| `clipsearch/indexer.py` | `index` command, index format |
| `clipsearch/search.py` | `search` command, scoring and smoothing |
| `clipsearch/temporal.py` | Before/after query parsing and masking |
| `clipsearch/action.py` | cp2: momentary-action detection and change bonus |
| `clipsearch/reject.py` | cp3: NOT_FOUND main-object test (and the rejected weakest-word rule, kept for the record) |
| `scripts/` | Contact sheet, answer-format checker, ranked-evidence dump, before/after evidence comparison, cp4 benchmark |
| `results/` | `cp1_baseline/`, `cp2/`, `cp2_baseline/` (frozen cp2 code on the 20 cp3 requests) and `cp3/` result sets; `cp3_*_eval.json` held-out runs of both rejection rules; `cp3_frozen_on_cp4/`, `cp4_parser/`, `cp4/` and `cp4_bench/` (measurements) |
| `experiments/` | Dev queries, dev labels, ablation runners and cost measurement (experiments only) |
| `tests/` | Unit tests, including the cp2 Q13 regression test (`test_action.py`) and cp3 rejection tests (`test_reject.py`) |
| `REPORT.md` | cp4 report (≤ 2 pages): measurements, improvement, failure analyses, suggestion decision |
| `NOTES.md` | Experiments, measurements, failure analysis |
| `docs/` | Code documentation generated with CodeWiki and checked by hand (`overview.md`; `index.html` viewer) |
| `AGENT_LOG.md` | Coding-agent log: instruction → check → decision |
| `CHANGELOG.md` | Changes per checkpoint |

## Credits

- **Footage:** MEVA, Kitware Inc. / IARPA, CC BY 4.0. See `CREDIT.txt`. The MP4s are **not** in this repository.
- **OpenCLIP** (`open_clip_torch`, MIT): model loading, tokenizers, pretrained weights.
- **SigLIP 2** weights (`timm/ViT-B-16-SigLIP2-256`, Google, Apache-2.0) via the Hugging Face Hub.
  Also compared (NOTES §3): LAION CLIP ViT-B-32 (laion2b), Apple DFN ViT-B-16, Meta PE-Core-B-16, SigLIP2 ViT-L-16.
- **PyAV** (FFmpeg bindings) for decoding, **OpenCV** for the contact sheet, **NumPy**, **PyTorch**.
- The prompt-ensembling idea comes from Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021).
- Code written with the Claude Code agent (see `AGENT_LOG.md`). No third-party code was copied verbatim.
