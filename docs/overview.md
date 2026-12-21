# ai2see-clip-project (`clipsearch`)

Natural-language video moment retrieval over a local video archive. Given a folder of videos (named by ID, e.g. `V1.mp4`) and a JSON list of text queries, the system returns, for each query, the single best `(video_id, time_s)` moment. Frames are sampled once, embedded with an OpenCLIP-family model (default `ViT-B-16-SigLIP2-256` / `webli`), and stored on disk; queries are then answered against the saved index.

The package is `clipsearch` (`__version__ = "0.1.0"`), driven by `main.py`. The whole module is documented on this single page (the code is small enough that no sub-module split was made).

## Architecture

```mermaid
flowchart LR
    CLI["main.py (index / search)"] --> IDX["indexer.py: build_index / run_index"]
    CLI --> SRCH["search.py: run_search"]
    IDX --> VID["video.py: list_videos, probe_size, iter_sampled_frames"]
    IDX --> VIEWS["views.py: view_boxes, min_view_px"]
    IDX --> ENC["model.py: Encoder"]
    IDX --> DEV["device.py: pick_device"]
    IDX --> DISK[("index dir: manifest.json, embeddings.npy, frames.json")]
    DISK --> SRCH
    SRCH --> ENC
    SRCH --> TEMP["temporal.py: parse, allowed_mask, episode"]
    SRCH --> ANS[("answers.json")]
    Q[("queries.json")] --> SRCH
    ANS --> CHK["scripts/check_answers.py"]
    ANS --> CS["scripts/contact_sheet.py"]
    DISK --> CHK
    DISK --> EVAL["experiments/dev_eval.py"]
```

## CLI contract (`main.py`)

```
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`index` options: `--videos` (required), `--out` (required), `--device auto|cuda|cpu`, `--model`, `--pretrained`, `--fps` (default 2), `--views full|s1|s2` (default `s2`), `--reuse-thr` (0 disables view reuse; default 0.1).
`search` options: `--index`, `--queries`, `--out` (all required), `--device`.
Both subcommands import their implementation lazily and return an exit code.

### queries.json
JSON array of `{"id", "text"}` (UTF‑8 BOM tolerated). Repo sample has Q01–Q05, including one temporal query ("...after the bus and bicycle are gone").

### answers.json
JSON array, one object per query, same order:

| field | meaning |
|---|---|
| `id` | query id |
| `status` | `FOUND` or `ERROR` as written by `run_search` (the checker also accepts `NOT_FOUND`) |
| `video_id` | file stem of the matched video (null on error) |
| `time_s` | seconds from stream start, rounded to 2 decimals |
| `score` | ranking score, 4 decimals |
| `error` | only on `ERROR` entries (message) |

Example from the repo: `{"id":"Q01","status":"FOUND","video_id":"V1","time_s":45.5,"score":0.198}`. A failing query yields an `ERROR` entry instead of aborting the others.

## Indexing pipeline

Implemented in `clipsearch/indexer.py` (`build_index`, `run_index`), using `video.py`, `views.py`, `model.py`, `device.py`.

```mermaid
sequenceDiagram
    participant I as build_index
    participant V as video.py
    participant W as views.py
    participant E as Encoder
    I->>V: list_videos(dir)
    loop each video
        I->>V: probe_size(path)
        I->>W: min_view_px() decides decode downscale
        loop sampled frames
            V-->>I: SampledFrame(rgb, time_s, frame_idx)
            I->>W: view_boxes(w, h, view_set)
            I->>E: frame_to_views(rgb, boxes)
            I->>I: 16x16 thumbnail diff vs last encoded version
            I->>E: encode_views(changed views, batches of 64)
        end
    end
    I->>I: write embeddings.npy, frames.json, manifest.json
```

- **Discovery** (`list_videos`): files with extensions `.mp4 .mov .mkv .avi .m4v .webm`; video ID = file stem; duplicate stems raise; sorted by ID.
- **Sampling** (`iter_sampled_frames`, PyAV): decodes every frame, keeps the first frame at/after each grid point `k/fps`; timestamps come from PTS relative to stream start (fallback `idx/rate`). Only kept frames are converted to RGB, optionally downscaled by swscale (`out_size`).
- **Decode resolution**: scale = `min(1, encoder image_size / min_view_px)`, so the smallest view still has at least the encoder input size.
- **Multi-view crops** (`views.py`): `full` (letterboxed whole frame), `s1` (full-height squares across the width), `s2` (half-height squares). View sets: `full`=[full], `s1`=[full,s1], `s2`=[full,s1,s2]. Tile counts are the fewest equal squares covering the frame, evenly spread (overlapping). `make_views`/`letterbox` are PIL helpers; the indexer path uses the torch implementation in `Encoder.frame_to_views` (crop → bicubic antialiased square resize → normalize on device).
- **Embedding reuse**: each view is reduced to a 16×16 thumbnail; if the max per-block mean absolute difference versus the last *encoded* version is ≤ `reuse_thr`, that embedding is reused. Reference is the last encoded version, so slow drift still triggers re-encoding.
- **Encoder** (`model.py`): OpenCLIP model with fp16 autocast on CUDA; outputs L2-normalized features. Text queries use prompt ensembling with `TEMPLATES` (`"{}"`, `"a photo of {}"`, `"a surveillance camera image of {}"`, `"a CCTV frame showing {}"`), averaged and renormalized. It records `logit_scale` and (for SigLIP) `logit_bias`.
- **Device** (`device.py`): `auto` → CUDA if available else CPU.

### On-disk index format (directory)

| file | contents |
|---|---|
| `embeddings.npy` | float16 `[n_frames, n_views, dim]`, L2-normalized per view |
| `frames.json` | list of `{video_id, frame_idx, time_s}` aligned with embedding rows (videos contiguous, time-ordered) |
| `manifest.json` | `format: 1`, `clipsearch_version`, `model` (name, pretrained, image_size, logit_scale, logit_bias), `sampling` (`uniform_pts_grid`, fps), `views` (set, names, reuse_thr, encoded, total), `device`, per-video info (file, width, height, decoded_as, fps, duration_s, frame counts, seconds), `n_frames`, `n_views_embedded`, `embedding_shape`, `timing_s`, `env` (python/torch/open_clip/platform), `created_unix`, `index_bytes` |

Videos that decode no frames are skipped with a warning; all videos must produce the same number of views.

## Search / scoring pipeline

`clipsearch/search.py` (`Index`, `Searcher`, `clean_query`, `aggregate_views`, `smooth`, `load_queries`, `run_search`).

```mermaid
flowchart TD
    T["query text"] --> P["temporal.parse"]
    P --> M["main clause (or full text)"]
    M --> C["clean_query: strip lead-ins like Find/Show"]
    C --> EQ["Encoder.encode_query (prompt ensemble)"]
    EQ --> S["sims = emb @ q  (N x V)"]
    S --> R["optional + resid * (resid_emb @ q)"]
    R --> A["aggregate_views: full | max | mean_full_max"]
    A --> SM["rank = 0.5 * (raw + smoothed raw)"]
    SM --> MASK{"relation?"}
    MASK -- yes --> AM["allowed_mask: excluded frames = -inf"]
    MASK -- no --> ARG
    AM --> ARG["argmax -> video_id, time_s, score"]
```

- `Index` loads the three files, builds per-video contiguous `segments`, and computes "foreground" residual embeddings (each view minus its per-video temporal mean, renormalized) at load time.
- `Searcher` defaults: `agg="mean_full_max"` (average of the `full` view and the max over views), `smooth_s=1.0` (moving average in an odd number of frames, within each video only), `resid=0.0` (residual term off), `temporal=True`. The model is reloaded from the manifest's model name/pretrained tag.
- Final answer is the single argmax frame across all videos; `score` is the ranking score (not a probability).
- `run_search` warms the encoder, answers each query (catching exceptions per query), writes `answers.json`, and prints load time and median/max query latency.

### Before/after temporal parser (`temporal.py`)

Image-text encoders have no notion of order, and the reference clause pulls matches toward frames to exclude. So queries matching the regex `main (after|before|once|until|prior to|following) ref` are split into a main clause, relation (`after`/`before`; `before`, `until`, `prior to` → before, others → after) and reference entities (split on commas, `and`, `&`, `as well as`; determiner "the" added when missing). State tails ("is gone", "leaves", "arrives", …) are stripped; they select the anchor edge: "after X arrives/appears" → episode start, otherwise end for after; "before X" → start unless X is said to leave.

For each video and entity, `episode()` finds the contiguous run around the peak of the smoothed entity score above `median + EPISODE_FRAC (0.3) * (peak - median)`. A video is dropped if the entity's peak does not exceed the collection median by `PRESENCE_FRAC (0.35)` of the collection's dynamic range. "After" keeps frames later than `max(anchor edges) + MARGIN_S (0.5 s)`; "before" keeps frames earlier than `min(edges) - 0.5 s`. If no frame survives, `allowed_mask` returns `None` and the constraint is ignored (search runs over all frames), so the parser can only narrow results.

## Verification and evaluation scripts

- `scripts/check_answers.py --queries --answers --index`: validates the answers file against queries and the manifest: JSON array, same count and order, matching `id`, status in `{FOUND, NOT_FOUND, ERROR}`, for FOUND a known `video_id`, numeric `time_s` within `[0, duration_s]`, numeric `score`. Prints `FAIL ...` lines and exits non-zero on violation.
- `scripts/contact_sheet.py --answers --queries --videos [--out contact_sheet.jpg] [--cols 3]`: re-decodes the frame nearest each answer's `time_s` (640×360 tiles) and labels it with query ID, video ID, time, score and query text, as an independent check that timestamps point to the intended picture. Needs OpenCV.
- `experiments/dev_eval.py index_dir ... [--agg --smooth --resid --temporal --views --stride]`: offline ablation against hand-made labels in `experiments/dev_labels.json` (queries from `queries.json` plus `experiments/dev_queries.json`). Reports top-1 hit, predicted moment, rank of the first correct frame and a separation statistic. Dev labels are used only here, never by `main.py`.

## Dependencies

Pinned in `requirements.txt`: torch 2.11.0 / torchvision 0.26.0 (install first, GPU or CPU build per the file's comments), open_clip_torch, timm, transformers (SigLIP 2 tokenizer), av (PyAV/FFmpeg), numpy, pillow, opencv-python-headless (contact sheet only), pytest (tests only).
