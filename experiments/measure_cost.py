"""Cost of the cp2 action-aware term: query latency and memory, before vs after (NOTES C2.4).

    python experiments/measure_cost.py index [--repeats 5]

Both configurations run in the same process on the same loaded index and encoder, interleaved,
so the comparison is not skewed by warm-up or GPU clock state. Peak process memory is read from
the OS (Windows: PeakWorkingSetSize; elsewhere: ru_maxrss).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clipsearch.action import is_action_query  # noqa: E402
from clipsearch.search import Index, Searcher, load_queries  # noqa: E402


def peak_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = wintypes.HANDLE
        gpmi = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        gpmi.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        gpmi(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


ap = argparse.ArgumentParser()
ap.add_argument("index")
ap.add_argument("--queries", default="queries.json")
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()
ix = Index(a.index)
s = Searcher(ix)
s.enc.encode_query("warm-up")
qs = load_queries(a.queries)
lat = {0.0: [], 1.0: []}
act = {0.0: [], 1.0: []}
rss0 = peak_rss_mb()
for _ in range(a.repeats):
    for q in qs:
        for w in (0.0, 1.0):
            s.action_weight = w
            t = time.perf_counter(); s.answer(q["id"], q["text"]); dt = 1000 * (time.perf_counter() - t)
            lat[w].append(dt)
            if is_action_query(q["text"]):
                act[w].append(dt)
# the action term's only extra arrays: [N] motion + [N] bonus (float32) per action query
extra_kb = 2 * len(ix.times) * 4 / 1024
res = {"frames": int(len(ix.times)), "views": len(ix.view_names), "repeats": a.repeats,
       "latency_ms_median": {"before": round(float(np.median(lat[0.0])), 1), "after": round(float(np.median(lat[1.0])), 1)},
       "action_query_latency_ms_median": {"before": round(float(np.median(act[0.0])), 1),
                                          "after": round(float(np.median(act[1.0])), 1)},
       "extra_search_memory_kb_per_action_query": round(extra_kb, 1),
       "peak_process_rss_mb": round(peak_rss_mb(), 1), "peak_rss_before_queries_mb": round(rss0, 1),
       "device": str(s.enc.device)}
print(json.dumps(res, indent=1))
