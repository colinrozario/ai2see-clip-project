# AI2SEE: natural-language search over a video archive

Index a folder of silent videos once. Then answer natural-language questions with the single
strongest frame: `video_id` + `time_s` (seconds from the start of that MP4).

**Checkpoint 1 result:** all 5 task queries land on a frame showing the requested evidence (see
[`contact_sheet.jpg`](contact_sheet.jpg)). Method, experiments and failure analysis are in [`NOTES.md`](NOTES.md).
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
[{"id": "Q03", "status": "FOUND", "video_id": "V2", "time_s": 34.0, "score": 0.1801}]
```

- `--device auto|cuda|cpu` (default `auto`: CUDA when available).
- Experiment flags (defaults are the submitted configuration): `index --model --pretrained --fps --views --reuse-thr`.

### Score

`score` is the ranking score of the returned frame. It is a cosine similarity between the query's text embedding and the frame's
image embeddings: `0.5·cos(full frame) + 0.5·max over the 11 views`, averaged with its 1-second moving average.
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

## Results and measurements

| Query | Answer | Evidence at that frame |
|---|---|---|
| Q01 indoor waiting area with rows of benches | V1 @ 45.5 s | Waiting room, rows of black benches |
| Q02 large white bus through the parking lot | V2 @ 19.0 s | Coach bus crossing the lot |
| Q03 someone riding a bicycle between parked cars | V2 @ 34.0 s | Cyclist between the parked cars |
| Q04 person seated on a pink or red bench near a window | V1 @ 35.0 s | Person seated on the pink bench by the windows |
| Q05 pedestrian walking left after the bus and bicycle are gone | V2 @ 51.5 s | Lone pedestrian; bus and cyclist have left |

| Measurement | Value |
|---|---|
| Model / weights | OpenCLIP `ViT-B-16-SigLIP2-256` / `webli` |
| Device | CUDA, RTX 2050 4 GB, fp16 (CPU fallback verified) |
| Frames | 3,600 decoded, 240 sampled, 2,640 views (1,332 encoded, rest reused) |
| Index size | 4.07 MB |
| Indexing time | 27.3 s for 2 min of video (incl. 10.7 s model load) |
| Warm query latency | median about 55 ms (CUDA), about 250 ms (CPU) |

Details, ablations and the failure analysis are in NOTES §3–§7.

## Verification

```bash
python scripts/check_answers.py --queries queries.json --answers answers.json --index index   # format contract
python scripts/contact_sheet.py --answers answers.json --queries queries.json --videos videos --out contact_sheet.jpg
python -m pytest -q tests                                                                     # parser unit tests
python experiments/dev_eval.py index                                                                  # dev-set ablation
```

`experiments/dev_labels.json` holds hand-made time windows for the 5 task queries and 10 extra dev queries. **It is used only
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
| `scripts/` | Contact sheet and answer-format checker |
| `experiments/` | Dev queries, dev labels and ablation runner (experiments only) |
| `tests/` | Unit tests |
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
