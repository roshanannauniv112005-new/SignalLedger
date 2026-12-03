"""Poll Notion and incrementally reconcile changed pages into local Qdrant."""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

from dotenv import load_dotenv

from sync_notion import sync


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=300,
        help="How often to check Notion (default: every 5 minutes)",
    )
    args = parser.parse_args()
    if args.interval_seconds < 30:
        parser.error("--interval-seconds must be at least 30 to avoid excessive Notion API requests")
    principal_id = os.environ.get("RAG_PRINCIPAL_ID", "")
    qdrant_path = os.environ.get("QDRANT_LOCAL_PATH", "./data/qdrant")
    if not principal_id:
        parser.error("Set RAG_PRINCIPAL_ID in .env before starting the watcher")

    print(f"Watching Notion every {args.interval_seconds} seconds. Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            try:
                stats = sync(principal_id=principal_id, qdrant_path=qdrant_path)
                print(
                    f"[{datetime.now().isoformat(timespec='seconds')}] "
                    f"pages={stats['pages']} updated={stats['updated_pages']} "
                    f"unchanged={stats['unchanged_pages']} removed={stats['removed_pages']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{datetime.now().isoformat(timespec='seconds')}] sync failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        print("Notion watcher stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
