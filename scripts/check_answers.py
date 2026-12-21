"""Validate an answers file against the query file and the index (format contract check).

    python scripts/check_answers.py --queries queries.json --answers answers.json --index index

Checks: JSON array, exactly one answer per query in the same order, required fields and types,
status vocabulary, NOT_FOUND items are exactly {id, status}, video_id exists in the index, 0 <= time_s <= video duration.
Exits non-zero on any violation.
"""

import argparse
import json
import sys
from pathlib import Path

STATUSES = {"FOUND", "NOT_FOUND", "ERROR"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--index", required=True)
    a = ap.parse_args()
    qs = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))
    ans = json.loads(Path(a.answers).read_text(encoding="utf-8"))
    man = json.loads((Path(a.index) / "manifest.json").read_text(encoding="utf-8"))
    dur = {v["video_id"]: v["duration_s"] for v in man["videos"]}
    errs = []
    if not isinstance(ans, list):
        errs.append("answers is not a JSON array")
        ans = []
    if len(ans) != len(qs):
        errs.append(f"{len(ans)} answers for {len(qs)} queries")
    for i, (q, r) in enumerate(zip(qs, ans)):
        tag = f"[{i}] {q.get('id')}"
        if r.get("id") != q.get("id"):
            errs.append(f"{tag}: id mismatch/order ({r.get('id')})")
        if r.get("status") not in STATUSES:
            errs.append(f"{tag}: bad status {r.get('status')}")
        if r.get("status") == "NOT_FOUND" and set(r) != {"id", "status"}:
            errs.append(f"{tag}: NOT_FOUND must be exactly {{id, status}}, got {sorted(r)}")
        if r.get("status") == "FOUND":
            if r.get("video_id") not in dur:
                errs.append(f"{tag}: unknown video_id {r.get('video_id')}")
            t = r.get("time_s")
            if not isinstance(t, (int, float)) or not (0 <= t <= dur.get(r.get("video_id"), 0)):
                errs.append(f"{tag}: time_s {t} outside [0, {dur.get(r.get('video_id'))}]")
            if not isinstance(r.get("score"), (int, float)):
                errs.append(f"{tag}: score not numeric")
    for e in errs:
        print("FAIL", e)
    print("OK" if not errs else f"{len(errs)} problem(s)", f"- {len(ans)} answers checked")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
