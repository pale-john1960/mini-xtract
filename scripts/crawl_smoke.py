"""Fetch a small multilingual smoke corpus via public RSS feeds (see training/feeds.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.feeds import crawl  # noqa: E402
from training.silver import label_index  # noqa: E402

per_feed = int(sys.argv[1]) if len(sys.argv) > 1 else 8
print(crawl(per_feed=per_feed, delay=0.8))
print(label_index())
print("CRAWL+LABELS DONE")
