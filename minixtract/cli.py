"""Command line interface: `python -m minixtract page.html --json` (or `-` for stdin)."""
from __future__ import annotations

import argparse
import json
import sys

from .extract import extract


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="minixtract", description="Extract an article (title/authors/date/body) from HTML.")
    ap.add_argument("html", help="HTML file path, or '-' to read stdin")
    ap.add_argument("--url", default=None, help="source URL (helps metadata and relative links)")
    ap.add_argument("--model", default=None, help="model file (default: bundled model)")
    ap.add_argument("--lang", default=None, help="force language hint: en | fa | ja")
    ap.add_argument("--encoding", default=None, help="input encoding for bytes (default: auto from meta charset)")
    ap.add_argument("--markdown", action="store_true", help="also render body as Markdown")
    ap.add_argument("--pretty", action="store_true", help="indent JSON output")
    args = ap.parse_args(argv)

    raw = sys.stdin.buffer.read() if args.html == "-" else open(args.html, "rb").read()
    result = extract(raw, url=args.url, model=_load(args.model), lang=args.lang, with_markdown=args.markdown)
    if result is None:
        print(json.dumps({"error": "empty or unparsable input"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def _load(path):
    from .model import load_model

    return load_model(path)


if __name__ == "__main__":
    sys.exit(main())
