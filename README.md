# AI2SEE — Natural-language search over a video archive

Index a folder of silent videos once, then answer natural-language questions with the single strongest
frame: `video_id` + `time_s` (seconds from the start of that MP4).

> Status: Checkpoint 1 in progress. Sections marked _TBD_ are filled as each phase lands.

## Setup

Python 3.10+ (developed on 3.13, Windows 11).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# GPU (optional, CUDA 12.8 build):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU-only alternative:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

The code picks CUDA automatically when available and falls back to CPU (`--device cpu` forces it).

## Usage (from repository root)

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

- Videos are discovered in `--videos` and named by video ID (`V1.mp4` → `V1`).
- `queries.json`: JSON array of `{"id", "text"}`. Output: JSON array with exactly one item per input, same order:
  `{"id", "status", "video_id", "time_s", "score"}`.

## Method — _TBD_
## Score meaning — _TBD_
## Results and measurements — _TBD_ (see `NOTES.md`)

## Repository layout

| Path | Purpose |
|---|---|
| `main.py` | CLI (`index`, `search`) |
| `clipsearch/` | Library code (sampling, embedding, index I/O, search) |
| `scripts/` | Verification and contact-sheet tools |
| `NOTES.md` | Measurements, experiments, failure analysis |
| `AGENT_LOG.md` | Instruction → check → decision log for the coding agent |
| `CHANGELOG.md` | Changes per checkpoint |

## Credits

- Footage: MEVA (Kitware Inc. / IARPA), CC BY 4.0 — see `CREDIT.txt`. The MP4s are **not** in this repository.
- Libraries/models: cited in `NOTES.md` once selected.
