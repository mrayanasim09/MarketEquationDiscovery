# Data and code availability

Inflation and energy prices come from the Eurostat HICP database (https://ec.europa.eu/eurostat/data/database). Bilateral trade comes from Eurostat Comext (https://ec.europa.eu/eurostat/web/international-trade-in-goods/data/database). Both are public, and Eurostat's terms apply to them.

The code, configuration, raw data and processed data are at https://github.com/mrayanasim09/MarketEquationDiscovery under the MIT licence. The forecast, metric and test files are attached to its v2.2.0 release, and Section 3.4 of the paper lists their hashes.

`reproduce.sh` runs the benchmark reported in the paper, which was produced by commit `5c5be77`. A new run gives new file hashes, because each file stores the time of the run.
