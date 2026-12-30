# Data and code availability

All-items, energy and core prices come from the Eurostat HICP database (https://ec.europa.eu/eurostat/data/database). Bilateral trade comes from Eurostat Comext (https://ec.europa.eu/eurostat/web/international-trade-in-goods/data/database). Both are public, and Eurostat's terms apply to them.

The code, configuration, raw data and processed data are at https://github.com/mrayanasim09/MarketEquationDiscovery under the MIT licence. The result files are attached to its v2.3.0 release, and the `manifest.json` files in the repository hold their hashes.

`reproduce.sh` runs the main benchmark, which was produced by commit `e2d697c`. The other training settings, linear regressions, tuned networks and VAR models come from commit `2cbafec`, the anchored networks, the network autoregression and the simulated panels from commit `fa460ae`, and Tables 8 and 9 from commit `519e1dd`. A new run gives new file hashes, because each file stores the time of the run.
