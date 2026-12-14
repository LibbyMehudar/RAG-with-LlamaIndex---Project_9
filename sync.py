"""Sync the Pinecone index and data/extracted.json with the md files.

Only files whose content changed since the last run are processed.

    uv run sync.py               # sync once (index + structured data)
    uv run sync.py --dry-run     # only show what changed, no API calls
    uv run sync.py --watch 60    # keep syncing, check every 60 seconds
    uv run sync.py --only index  # or: --only extraction
    uv run sync.py --full        # rebuild everything from scratch
"""

import argparse
import time

from rag_with_llamaindex_project_2.sync import sync_all

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--dry-run", action="store_true", help="show changes only")
parser.add_argument("--full", action="store_true", help="rebuild everything")
parser.add_argument("--only", choices=["index", "extraction"], help="sync only one of them")
parser.add_argument(
    "--watch", type=int, metavar="SECONDS", help="keep running, check every SECONDS"
)
args = parser.parse_args()

if args.watch is not None and args.watch < 10:
    parser.error("--watch must be at least 10 seconds")
if args.watch and (args.full or args.dry_run):
    parser.error("--watch cannot be combined with --full or --dry-run")

options = dict(
    index=args.only in (None, "index"),
    extraction=args.only in (None, "extraction"),
)

if args.watch is None:
    sync_all(full=args.full, dry_run=args.dry_run, **options)
else:
    print(f"Watching for changes every {args.watch}s (Ctrl+C to stop)")
    try:
        while True:
            try:
                if sync_all(**options):
                    print(f"[{time.strftime('%H:%M:%S')}] synced")
            except Exception as e:  # keep watching after a failed run (network, rate limit)
                print(f"[{time.strftime('%H:%M:%S')}] sync failed: {e}")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("Stopped.")
