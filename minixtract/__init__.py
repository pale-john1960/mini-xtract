"""mini-xtract: local article extraction from raw HTML (English / Persian / Japanese)."""
from .text import count_words, detect_language, normalize_digits, token_f1, tokens_for_metric  # noqa: F401

__version__ = "0.1.0"


def extract(html, url=None, **kwargs):
    """Extract a structured article from HTML. Imported lazily to keep import time low."""
    from .extract import extract as _extract

    return _extract(html, url=url, **kwargs)
