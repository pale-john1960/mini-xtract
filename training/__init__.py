"""Training pipeline: data download, silver/gold labels, feature datasets, LightGBM heads, evaluation.

Layout
  feeds.py     RSS/Atom-driven crawler that saves article HTML (works without Hugging Face access)
  newsxlm.py   NewsXLM gold-label loader (parquet column projection; needs huggingface_hub access)
  silver.py    silver labels from publisher metadata + consensus body (trafilatura / readability / heuristic)
  dataset.py   HTML + labels -> block / container / candidate / page feature rows (parquet)
  train.py     LightGBM heads -> Platt calibration -> minixtract/models/model.json.gz (+ MODEL_CARD.md)
  evaluate.py  end-to-end metrics and baselines
  config.py    YAML config
"""
