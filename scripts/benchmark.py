"""Checkpoint 4 measurements: index build, cold start and warm repeated-search latency.

    python scripts/benchmark.py --videos videos --queries queries.json --label baseline
    python scripts/benchmark.py ... --label final   # same device, queries, resolution policy, inputs

Writes results/cp4_bench/<label>.json. What is measured, and how:

index      `main.py index` run as a fresh process, --index-runs times (default 3), into a scratch
           folder outside the index the system uses. Wall time includes interpreter start, imports,
           model load, decoding, view preprocessing and embedding, and writing to disk. GPU-synchronized
           stage times come from the manifest. Reports frames, on-disk size and an embeddings
           SHA-256, so a change can be shown to leave the index bit-identical (or not).
cold       a fresh process per run (--cold-runs, default 3): imports, index load, model load, then the
           first query answered (text encoding + scoring + rejection check), timed in the child and
           as parent wall clock. The OS file cache is NOT flushed between runs (disclosed).
warm       one process: load, one full warm-up pass over the query list (not timed), then --passes
           (default 5, >= 3) timed passes. Each query is timed individually with
           torch.cuda.synchronize() before every clock read. No query embedding or answer cache
           exists in the system: every pass re-encodes every query. Answers must be identical
           across passes and are checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def pct(xs, q):
    import numpy as np
    return round(float(np.percentile(xs, q)), 2)


def summary(xs):
    import numpy as np
    return {"n": len(xs), "median": round(float(np.median(xs)), 2), "p95": pct(xs, 95),
            "mean": round(float(np.mean(xs)), 2), "min": round(float(min(xs)), 2), "max": round(float(max(xs)), 2)}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- child: cold start
def cold_child(index_dir: str, queries: str, device: str, batch: str = "1") -> None:
    t0 = time.perf_counter()
    import torch  # noqa: F401
    sys.path.insert(0, str(ROOT))
    from clipsearch.search import Index, Searcher, load_queries
    t_import = time.perf_counter()
    ix = Index(index_dir)
    t_index = time.perf_counter()
    s = Searcher(ix, device=device)
    s.batch_text = batch == "1"
    sync = torch.cuda.synchronize if s.enc.device.startswith("cuda") else (lambda: None)
    sync()
    t_model = time.perf_counter()
    q = load_queries(queries)[0]
    a = s.answer(q["id"], q["text"])
    sync()
    t_first = time.perf_counter()
    print(json.dumps({"imports_s": t_import - t0, "index_load_s": t_index - t_import, "model_load_s": t_model - t_index,
                      "first_query_s": t_first - t_model, "in_process_total_s": t_first - t0, "answer": a}))


# ---------------------------------------------------------------- parent
def run_index(videos: str, runs: int, device: str, scratch: Path) -> dict:
    out = []
    for r in range(runs):
        d = scratch / f"index_run{r}"
        shutil.rmtree(d, ignore_errors=True)
        t = time.perf_counter()
        subprocess.run([PY, "main.py", "index", "--videos", videos, "--out", str(d), "--device", device],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        wall = time.perf_counter() - t
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        out.append({"wall_s": round(wall, 2), **{k: v for k, v in m["timing_s"].items()},
                    "frames": m["n_frames"], "views_encoded": m["views"]["encoded"], "views_total": m["views"]["total"],
                    "bytes_on_disk": sum(p.stat().st_size for p in d.iterdir() if p.is_file()),
                    "embeddings_sha256": file_sha(d / "embeddings.npy"), "frames_sha256": file_sha(d / "frames.json"),
                    "decoded_as": [v["decoded_as"] for v in m["videos"]]})
    import numpy as np
    keys = ["wall_s", "total", "model_load", "decode", "views", "embed"]
    return {"runs": out, "median_s": {k: round(float(np.median([o[k] for o in out if k in o])), 2)
                                      for k in keys if k in out[0]},
            "frames": out[0]["frames"], "bytes_on_disk": out[0]["bytes_on_disk"],
            "deterministic_across_runs": len({o["embeddings_sha256"] for o in out}) == 1,
            "index_dir": str(scratch / "index_run0")}


def run_cold(index_dir: str, queries: str, runs: int, device: str, batch: bool = True) -> dict:
    out = []
    for _ in range(runs):
        t = time.perf_counter()
        p = subprocess.run([PY, __file__, "--_cold", index_dir, queries, device, "1" if batch else "0"], cwd=ROOT, check=True,
                           capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
        wall = time.perf_counter() - t
        r = json.loads(p.stdout.strip().splitlines()[-1])
        out.append({"process_wall_s": round(wall, 3), **{k: round(v, 3) for k, v in r.items() if k != "answer"}})
    import numpy as np
    return {"runs": out, "median_s": {k: round(float(np.median([o[k] for o in out])), 3) for k in out[0]}}


def run_warm(index_dir: str, queries: str, passes: int, device: str, batch: bool = True) -> dict:
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT))
    from clipsearch.search import Index, Searcher, load_queries
    ix = Index(index_dir)
    s = Searcher(ix, device=device)
    s.batch_text = batch
    cuda = s.enc.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    qs = load_queries(queries)

    # count text-encoder calls (feature extraction) per query, for the profile
    calls = {"n": 0, "s": 0.0}
    enc_texts = s.enc.encode_texts

    def counted(texts):
        sync(); t = time.perf_counter()
        r = enc_texts(texts)
        sync(); calls["s"] += time.perf_counter() - t; calls["n"] += 1
        return r
    s.enc.encode_texts = counted

    def one_pass():
        lat, ans, ncalls, tenc = [], [], [], []
        for q in qs:
            calls["n"], calls["s"] = 0, 0.0
            sync(); t = time.perf_counter()
            a = s.answer(q["id"], q["text"])
            sync(); lat.append(1000 * (time.perf_counter() - t))
            ans.append(a); ncalls.append(calls["n"]); tenc.append(1000 * calls["s"])
        return lat, ans, ncalls, tenc

    one_pass()  # warm-up pass, not timed
    all_lat, per_query, answers0, identical = [], {q["id"]: [] for q in qs}, None, True
    enc_ms, ncalls = [], None
    for _ in range(passes):
        lat, ans, nc, te = one_pass()
        all_lat += lat; enc_ms += te; ncalls = nc
        for q, x in zip(qs, lat):
            per_query[q["id"]].append(round(x, 2))
        if answers0 is None:
            answers0 = ans
        identical &= ans == answers0
    return {"passes": passes, "queries_per_pass": len(qs), "latency_ms": summary(all_lat),
            "text_encoding_ms": summary(enc_ms),
            "text_encoder_calls_per_query": {"total": int(sum(ncalls)), "per_query": dict(zip([q["id"] for q in qs], ncalls))},
            "per_query_median_ms": {k: round(float(np.median(v)), 2) for k, v in per_query.items()},
            "answers_identical_across_passes": bool(identical), "answers": answers0,
            "gpu_mem_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--_cold":
        cold_child(*sys.argv[2:6])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--label", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--index-runs", type=int, default=3)
    ap.add_argument("--cold-runs", type=int, default=3)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--no-batch-text", action="store_true", help="cp3 text encoding (one call per text) for A/B")
    ap.add_argument("--skip-index", default=None, help="reuse this index dir instead of building (search-only A/B)")
    ap.add_argument("--scratch", default=None, help="folder for the benchmark's own index builds (default: temp)")
    a = ap.parse_args()
    if a.passes < 3:
        ap.error("--passes must be >= 3")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    scratch = Path(a.scratch or tempfile.mkdtemp(prefix="clipsearch_bench_"))
    scratch.mkdir(parents=True, exist_ok=True)

    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"[bench] {a.label}: indexing x{a.index_runs} ...", flush=True)
    if a.skip_index:
        m = json.loads((Path(a.skip_index) / "manifest.json").read_text(encoding="utf-8"))
        idx = {"skipped": True, "index_dir": a.skip_index, "frames": m["n_frames"], "median_s": {"wall_s": None},
               "bytes_on_disk": sum(p.stat().st_size for p in Path(a.skip_index).iterdir() if p.is_file())}
    else:
        idx = run_index(a.videos, a.index_runs, dev, scratch)
    print(f"[bench] index median wall {idx['median_s']['wall_s']} s; cold start x{a.cold_runs} ...", flush=True)
    cold = run_cold(idx["index_dir"], a.queries, a.cold_runs, dev, not a.no_batch_text)
    print(f"[bench] cold median {cold['median_s']['process_wall_s']} s; warm {a.passes} passes ...", flush=True)
    warm = run_warm(idx["index_dir"], a.queries, a.passes, dev, not a.no_batch_text)
    res = {
        "label": a.label, "batch_text": not a.no_batch_text,
        "commit": sh(["git", "rev-parse", "HEAD"]), "dirty_files": sh(["git", "status", "--short", "--", "clipsearch", "main.py"]),
        "device": dev, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else None,
        "env": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
                "cpu_count": os.cpu_count()},
        "inputs": {"videos": {p.name: p.stat().st_size for p in sorted(Path(ROOT / a.videos).glob("*.mp4"))},
                   "queries_sha256": file_sha(ROOT / a.queries)},
        "caching": ("Model weights are read from the local Hugging Face disk cache (no download). Index and video "
                    "files may be in the OS page cache after the first run (not flushed). Warm runs: CUDA kernels "
                    "and the tokenizer are warmed by one untimed pass over all queries. The system keeps no "
                    "query-embedding or answer cache: every timed query re-encodes its text and rescans the index."),
        "index": {**idx, "index_dir": "<scratch>/" + Path(idx["index_dir"]).name},  # no local paths in results
        "cold_start": cold, "warm": warm,
    }
    out = ROOT / "results" / "cp4_bench" / f"{a.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    w = warm["latency_ms"]
    print(f"[bench] frames {idx['frames']} | index {idx['median_s']['wall_s']} s "
          f"(load {idx['median_s'].get('model_load')}, decode {idx['median_s'].get('decode')}, "
          f"views {idx['median_s'].get('views')}, embed {idx['median_s'].get('embed')}) | "
          f"{idx['bytes_on_disk'] / 1e6:.2f} MB | cold {cold['median_s']['process_wall_s']} s | "
          f"warm median {w['median']} ms, p95 {w['p95']} ms | identical {warm['answers_identical_across_passes']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
