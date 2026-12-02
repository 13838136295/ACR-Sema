# Third-party notices

## DCHL

Yantong Lai, Yijun Su, Lingwei Wei, Tianqi He, Haitao Wang, Gaode Chen, Daren Zha, Qiang Liu and Xingxing Wang. [Disentangled Contrastive Hypergraph Learning for Next POI Recommendation](https://doi.org/10.1145/3626772.3657726), SIGIR 2024, pp. 1452–1462.

The [upstream repository](https://github.com/icmpnorequest/SIGIR2024_DCHL) has an Apache License 2.0 file and a separate MIT notice in its README, both included here as published. The upstream source headers retain the original attribution to Yantong Lai.

- `model_original.py` carries the original graph implementation.
- `model.py` adapts graph dropout to follow training and evaluation mode for the chronological protocol.
- `dataset.py` supports snapshots with explicit user IDs and imports the neighboring graph utilities.
- `utils.py` provides the upstream sparse graph utilities.

See [the upstream LICENSE](LICENSE) and [the upstream README's MIT notice](LICENSE-README-MIT.txt).

## External inputs

The semantic stage uses separately obtained Qwen2.5-7B-Instruct weights. Dataset, checkpoint and model-weight distribution terms are separate from the source code notices above.
