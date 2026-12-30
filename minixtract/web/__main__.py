"""`python -m minixtract.web [--port 8765] [--download] [--train] [--no-browser]`."""
import argparse
import sys
from pathlib import Path

from .server import serve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minixtract.web")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--download", action="store_true", help="download data before serving")
    ap.add_argument("--train", action="store_true", help="download + train before serving")
    ap.add_argument("--cache", default="data/cache")
    args = ap.parse_args(argv)
    if args.download or args.train:
        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        from training.config import load
        from training.run_pipeline import do_download, do_train

        cfg = load(str(root / "configs" / "full.yaml"))
        cfg["data"]["raw_dir"] = args.cache
        cfg["data"]["labels"] = f"{args.cache}/rss/labels.jsonl,{args.cache}/newsxlm/labels.jsonl"
        cfg["data"]["features_dir"] = str(Path(args.cache).parent / "features")
        cfg["model_path"] = str(root / "minixtract" / "models" / "model.json.gz")
        do_download(cfg)
        if args.train:
            do_train(cfg, holdout=0.34)
    return serve(host=args.host, port=args.port, open_browser=not args.no_browser, cache_dir=args.cache)


if __name__ == "__main__":
    sys.exit(main())
