# Data and code availability

Inflation and energy prices come from the Eurostat HICP database (https://ec.europa.eu/eurostat/data/database). Bilateral trade comes from Eurostat Comext (https://ec.europa.eu/eurostat/web/international-trade-in-goods/data/database). Both are public, and Eurostat's terms apply to them.

The code, configuration, raw data and processed data are at https://github.com/mrayanasim09/MarketEquationDiscovery under the MIT licence. The forecast, metric and test files are not in the repository because of their size. Section 3.4 of the paper lists their hashes.

`reproduce.sh` runs the full benchmark. The graph construction was corrected after the saved run, so a new run does not reproduce the reported GNN results.
