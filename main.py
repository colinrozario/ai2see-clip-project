"""CLI entry point.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description="Natural-language video moment search")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="Index every video in a folder once and save the index to disk")
    pi.add_argument("--videos", required=True, help="Folder of videos named by video ID (e.g. V1.mp4)")
    pi.add_argument("--out", required=True, help="Output index directory")
    pi.add_argument("--device", default="auto", help="auto | cuda | cpu")
    pi.add_argument("--model", default=None, help="OpenCLIP model name (default: see clipsearch/model.py)")
    pi.add_argument("--pretrained", default=None, help="OpenCLIP pretrained tag")
    pi.add_argument("--fps", type=float, default=None, help="Sampling rate in frames per second (default 2)")
    pi.add_argument("--views", default=None, choices=["full", "s1", "s2"], help="Multi-view crop set (default s2)")
    pi.add_argument("--reuse-thr", type=float, default=None, dest="reuse_thr",
                    help="Reuse a view's embedding if unchanged (max 16x16-block diff below this); 0 = off")

    ps = sub.add_parser("search", help="Answer queries against a saved index")
    ps.add_argument("--index", required=True, help="Index directory written by `index`")
    ps.add_argument("--queries", required=True, help="JSON array of {id, text}")
    ps.add_argument("--out", required=True, help="Output answers JSON")
    ps.add_argument("--device", default="auto", help="auto | cuda | cpu")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "index":
        from clipsearch.indexer import run_index  # implemented in Phase 1
        return run_index(args)
    if args.cmd == "search":
        from clipsearch.search import run_search  # implemented in Phase 2
        return run_search(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
