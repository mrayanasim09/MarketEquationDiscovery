# Graph models

This page describes the v2.1 models and graphs that the paper reports. Their code is in commit `9deb0a6`. The corrected versions are in `src/models/v2_2/`.

Both models are written in plain PyTorch. They have no attention and no dropout.

- **GCN:** one graph convolution with hidden size 16, a ReLU and a linear output. It sees the latest available quarter.
- **Temporal Graph:** the same convolution on each of the last four quarters, followed by an LSTM and a linear output.

## Graphs

Row `i` of a graph holds the weights that country `i` places on the other countries.

| Graph | Weight that country i places on country j |
|---|---|
| `directed_trade` | Exports from i to j |
| `log_trade` | Log of one plus exports from i to j |
| `import_dependence` | Exports from i to j, divided by total imports of j |
| `top_k_incoming` | Exports from i to j, if i is among the five largest suppliers of j |
| `reversed` | Imports of i from j |
| `undirected` | Exports plus imports between i and j |
| `degree_preserving_random` | Export values shuffled among existing links |
| `identity_no_trade` | None; each country uses only its own inputs |

Each trade graph is row-normalised, then given a self-loop of equal weight, so a country's own inputs and its partners count for half each. The saved v2.1 results used an earlier version that added the self-loop before normalising. Next to trade values in euros, that self-loop had almost no weight.

Only `reversed` weights partners by a country's own imports. `import_dependence` and `top_k_incoming` are named after the importer, but each row describes a country's export destinations.
