# Limitations

Section 6.3 of the paper discusses these.

- The design was corrected after earlier results for the same test period had been seen.
- The test period contains a single episode of high inflation, and most of the GCN's higher error with trade graphs comes from it.
- With the surge in the sample, comparisons of forecasts have little power. In simulated panels no model finds a spillover against no links, whatever its size (Section 5.5 of the paper). All surge panels share the actual common path.
- The size of the gap between networks with and without links depends on the training settings. Only the two GNNs were tuned, on four held-out origins at a time, and tuning raised their error in 17 of 18 cases.
- The first forecasts rest on 16 to 19 quarters of data.
- The Minnesota BVAR, the global VAR, the tuned networks, the anchored networks, the network autoregression and the simulation were added after the main results were known. The global VAR has two variables per country and no common factor. The unrestricted VAR has too many coefficients for this sample.
- The import shares leave out countries outside the EU, and the trade data combine two Eurostat releases.
- The prediction intervals in the result files are too narrow, and the paper does not use them.
- The data are revised releases, not those available at each forecast date.
- The results apply to the 27 EU countries at quarterly frequency. They concern forecast accuracy and do not identify causes of inflation.
