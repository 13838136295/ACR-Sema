# ACR-Sema

Research code for *ACR-Sema: Adaptive candidate reranking with semantic representation learning for next POI recommendation*, by Xiaokun Li, Zhichun Jia, Shiqi Zhang, Yukai Wang and Xing Xing.

ACR-Sema ranks revisit and discovery candidates jointly using a three-head listwise reranker. Its catalog scorer combines three graph views, a gated history residual and quality-weighted language-model semantics. For the complete model, follow the chronological training steps and then [build and score the joint candidate pool](adaptive_reranking/README.md).

## Setup

Use Python 3.12. The release checks used PyTorch 2.5.1 with CUDA 12.1, NumPy 2.4.4 and SciPy 1.17.1. Install the matching PyTorch build for your machine, then install the remaining dependencies and run the unit checks from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s src -p "test_*.py"
python src/run.py --help
```

The commands default to CUDA. `--device cpu` is available for inspection and experiments on smaller inputs. Device and library versions can affect rank ties and training. Use only trusted research inputs for files in the original pickle format.

## Data and checkpoints

The code release includes the model definitions, configurations, and three fitted joint reranking heads. Supply the datasets and time-aligned records separately. Train the catalog scorer and branch rankers with the commands below or supply their matching archived checkpoints. The paper uses the DCHL preprocessed Foursquare data for NYC and TKY and a separately prepared regional Gowalla catalog for CA. Preserve the catalog order when supplying coordinates, categories and embeddings. `PAPER_INPUTS.json` gives the expected SHA-256 hashes for exact replay. The offline scripts regenerate the semantic inputs from the source data.

Each input directory has this layout:

| Name | Contents |
| --- | --- |
| `coordinates.pkl` | Mapping from zero-based POI ID to latitude and longitude. |
| `semantics.npz` | Catalog-ordered arrays `attr_main`, `attr_sub`, `attr_style`, `attr_func`, `attr_price`, `attr_time`, `text_hidden`, and `text_mask`. |
| `semantics_属性词表.json` | Vocabulary lists keyed by `main`, `sub`, `style`, `func`, `price`, and `time`. The name follows the cache export convention. |
| `train.pkl`, `validation.pkl`, `test.pkl` | Each file contains `[sessions, labels]`. The first object maps user IDs to lists of sessions, each a list of POI IDs. The second maps the same IDs to next-POI labels. Validation and its query metadata apply to the chronological protocol. |
| `validation_queries.json`, `test_queries.json` | Chronological eligibility and group membership. The evaluation reads `query_users` as ordered user IDs and `history_unseen` as aligned booleans. |

For the benchmark, use the DCHL-format `train_poi_zero.txt` and `test_poi_zero.txt` as `train.pkl` and `test.pkl`. They are pickle files despite their original extension.

For chronological evaluation, use the paper snapshots or build them from the aligned event archive. Its `tr_ts`, `te_ts`, `tr_poi` and `te_poi` arrays are indexed by user and position. The corresponding `tr_time_mask` and `te_time_mask` mark aligned entries. Timestamps are seconds in UTC. The loader uses the length of `poi_time_hist` as the catalog size. CA uses a TKY reference alignment to set the split quantiles.

```bash
python src/prepare_chronological.py --city NYC --alignment inputs/nyc_aligned.npz --out inputs/chronological/NYC
python src/prepare_chronological.py --city CA --alignment inputs/ca_aligned.npz --tky-alignment inputs/tky_aligned.npz --out inputs/chronological/CA
```

Place the matching coordinates, semantic cache and vocabulary beside the resulting snapshots.

## Train the catalog scorer and the two rankers

The chronological scorer selects the earliest epoch with the highest validation Recall@5. The discovery ranker fits on the target city's chronological training snapshot.

```bash
python src/run.py train-scorer --city NYC --data inputs/chronological/NYC --out runs/nyc-catalog
python src/run.py fit-discovery --city NYC --data inputs/chronological/NYC --out runs/nyc-discovery-chronological --device cpu
```

The revisit ranker uses cross-fitted scores on the benchmark **training** file of its source city. Fit the source catalog models, build the mixed pools, then fit the linear residual.

```bash
python src/run.py fit-revisit-oof --city TKY --data inputs/benchmark/TKY --out runs/tky-oof
python src/candidate_features.py --run runs/tky-oof --pool context
python src/train_head.py --run runs/tky-oof --out runs/tky-revisit
```

The fitted revisit checkpoint is `runs/tky-revisit/linear_common_2024/head.pt`. For chronological experiments, use TKY as the revisit donor for NYC and CA, and NYC for TKY. The original benchmark uses the TKY revisit head in all cities. To train its discovery head, use `fit-discovery --protocol benchmark` with the benchmark training inputs for NYC or TKY. In the CA benchmark, use the TKY discovery checkpoint.

## Reproduce the catalog and fixed-slot controls

```bash
python src/run.py chronological --city NYC --data inputs/chronological/NYC --checkpoint runs/nyc-catalog/checkpoint.pt --revisit-head runs/tky-revisit/linear_common_2024/head.pt --discovery-head runs/nyc-discovery-chronological/discovery_head.npz --out results/chronological-nyc
python src/run.py benchmark --city NYC --data inputs/benchmark/NYC --checkpoint checkpoints/benchmark/NYC/best.pt --revisit-head runs/tky-revisit/linear_common_2024/head.pt --discovery-head runs/nyc-discovery-benchmark/discovery_head.npz --out results/benchmark-nyc
```

The original benchmark uses the archived checkpoint, shuffled batches of 200, equal-weight batch averaging, and the original directed-view dropout behavior at inference. The chronological evaluation uses validation-selected checkpoints, equal-weight query aggregation, and disables graph dropout at inference. Its calibration is fitted from validation queries. Both commands save `metrics.json`, `ranks.npz` and the input manifest. The chronological command also writes the calibration and discovery-odds sensitivity results. In chronological outputs, `full` denotes the catalog scorer and `both` denotes the fixed-slot control with both rankers enabled.

## Adaptive reranking

See [adaptive reranking](adaptive_reranking/README.md) for the fitted heads, validation selection, feature-cache construction and scoring commands.

## Build the semantic inputs

Install `requirements-semantic.txt` for the optional preprocessing commands. The frozen Qwen weights are loaded individually by the annotation and encoding processes.

```bash
python semantic/map_categories.py --dataset NYC --raw inputs/raw/nyc.tsv --coords inputs/benchmark/NYC/coordinates.pkl --out inputs/benchmark/NYC/categories.json
python semantic/annotate.py --dataset NYC --mapping inputs/benchmark/NYC/categories.json --out inputs/benchmark/NYC/annotations.jsonl
python semantic/encode.py --dataset NYC --mapping inputs/benchmark/NYC/categories.json --annotation inputs/benchmark/NYC/annotations.jsonl --out inputs/benchmark/NYC/semantics.npz
```

## Implementation map

| Component | Files |
| --- | --- |
| Graph integration, place semantics, gated frequency residual, training losses | `src/catalog_model.py`, `src/catalog_data.py` |
| Offline category and description encoding | `semantic/` |
| Revisit out-of-fold scoring, retrieval, training | `src/oof.py`, `src/oof_model.py`, `src/candidate_features.py`, `src/train_head.py` |
| Discovery retrieval and ranking | `src/discovery.py` |
| Joint candidate features, validation fitting and inference | `adaptive_reranking/cache.py`, `adaptive_reranking/fit.py`, `adaptive_reranking/score.py` |
| Slot assignment and calibrated cross-type comparison | `src/routing.py`, `src/chronological.py` |
| Protocols and recorded settings | `src/run.py`, `src/benchmark.py`, `src/prepare_chronological.py`, `configs/` |

`SOURCE_PROVENANCE.json` records the source hashes for code carried over from the experiments. The release checks rebuilt all three chronological splits byte for byte and matched the archived NYC per-query rankings for both evaluation protocols. Refit on the archived NYC fold features, the revisit ranker recovered the same weights and checkpoint epoch. A one-epoch catalog training check also reproduced the first archived NYC validation Recall@5.

The reused DCHL graph layers and data utilities are in `src/_vendor/dchl/`, alongside their [source and license notices](src/_vendor/dchl/NOTICE.md).

## License

ACR-Sema code is licensed under the [Apache License, Version 2.0](LICENSE). The bundled DCHL components retain their upstream licenses and attribution as documented in the [third-party notice](src/_vendor/dchl/NOTICE.md).
