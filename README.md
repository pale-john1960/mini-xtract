# mini-xtract

Local, CPU-only article extraction from raw HTML for **English, Persian and Japanese**:
title, authors, publication date and body text, predicted by small gradient-boosted-tree models over
text-block features — no browser, no network calls at inference.

```python
from minixtract import extract
article = extract(html, url="https://example.org/post")
article.title, article.authors, article.published_at, article.is_article, article.body_text
```

Status: early development — see [`dev/PLAN.md`](dev/PLAN.md) and [`dev/HANDOFF.md`](dev/HANDOFF.md).
New here? Read `dev/HANDOFF.md` first.
