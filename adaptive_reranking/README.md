# Adaptive candidate reranking

The chronological model uses the catalog and branch checkpoints described in the root README. The adaptive head receives their ordered candidate union and a 43-column feature array. The scorer augments the array with the query context and city indicators, computes the three fitted candidate probability vectors, and returns their mean in descending order.

Install the root requirements and the additional dependency listed in this directory. Build the cache from the chronological snapshots, their aligned event archive, and the fitted catalog and branch scorers. The category JSON maps POI IDs to raw category strings in catalog order. The chronological preparation command in the root README writes the required `split_metadata.json`.

```text
python adaptive_reranking/cache.py test --city NYC --data inputs/chronological/NYC --alignment inputs/nyc_aligned.npz --categories inputs/nyc_categories.json --checkpoint runs/nyc-catalog/checkpoint.pt --revisit-head runs/tky-revisit/linear_common_2024/head.pt --discovery-head runs/nyc-discovery-chronological/discovery_head.npz --output runs/adaptive-cache
python adaptive_reranking/score.py NYC runs/adaptive-cache/NYC_test.npz results/NYC_adaptive.npz
```

POI IDs use the catalog order and candidate padding uses ID -1. `score.py` loads the included heads and accepts compatible caches with `items`, `features`, and `user` arrays. The manuscript's LaTeX archive records the frozen validation lock and test ranks for the reported run.

To refit the heads, build `validation` caches for all three cities in the same output directory and run `python adaptive_reranking/fit.py validation runs/adaptive-cache`. Then build each `test` cache with `--require-validation-lock` and run `python adaptive_reranking/fit.py test runs/adaptive-cache`. This creates a lock for the scripts and inputs used in that run. The accompanying `model.pt` is the frozen ensemble used by the scoring entry point.

Run python adaptive_reranking/ablate.py REFERENCE-RUN NEW-OUTPUT with the frozen reference run and feature caches to refit the training controls and score the matched inference controls. The seven planned controls are retained in the evaluation record.
