# Agent log

Coding agent: Claude Code (Claude Opus 5.5). Format per entry: **instruction → check run → decision**.
Only real entries from this project; no private chat transcripts.

## Checkpoint 1

### 1. Environment
- **Instruction:** "Install CUDA torch, start Phase 0."
- **Check:** `nvidia-smi` showed an RTX 2050 (4 GB) but `torch.cuda.is_available()` was `False` — the global torch was a CPU-only build (`2.11.0+cpu`).
- **Decision:** Install the CUDA (cu128) torch build into a project-local `.venv` instead of replacing the global install, so other projects are untouched and the dependency set is reproducible. Code auto-selects CUDA and falls back to CPU, since the evaluator's hardware is unknown.
