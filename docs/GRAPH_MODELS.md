# Graph models

The models are in `src/models/v2_2/forecasters.py` and the graphs in `src/models/v2_2/graphs.py`. They are written in plain PyTorch, without dropout.

- **GCN:** one graph convolution with hidden size 16, a ReLU and a linear output. It sees the latest available quarter.
- **Temporal Graph:** the same convolution on each of the last four quarters, followed by an LSTM and a linear output.
- **Attention network:** four quarters of input and learned weights on other countries, which start from the graph. It runs only as an anchored network.

The anchored versions of all three predict the difference between inflation and the seasonal-mean forecast (`src/models/v2_2/followup.py`).

The convolution has separate weights for a country's own inputs and for its partners' inputs, so no graph can remove a country's own history.

## Graphs

Row `i` of a graph holds the weights that country `i` places on the other countries. Rows sum to 1 and the diagonal is 0. In `identity_no_trade` every weight is 0.

| Graph | Weight that country i places on country j |
|---|---|
| `import_share` | Imports of i from j |
| `export_share` | Exports from i to j |
| `undirected` | Imports plus exports between i and j |
| `log_trade` | Log of one plus imports of i from j |
| `top_k_incoming` | Imports of i from j, if j is among the five largest suppliers of i |
| `degree_preserving_random` | Import values shuffled among existing links |
| `uniform` | The same weight for every other country |
| `identity_no_trade` | None; each country uses only its own inputs |

The first five are trade graphs. The other three are controls.
