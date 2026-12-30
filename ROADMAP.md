# Roadmap

## Done

- **v1.0.0**: first study, with 23 countries and CEPII BACI trade data.
- **v2.0.0**: new benchmark code that saves every result to file.
- **v2.1.0**: expanding windows, prediction intervals, eight graphs and Diebold-Mariano tests. Its results contain an error in the trade graphs.
- **v2.2.0**: corrected benchmark ([protocol](docs/research_protocol_v2_2.md)). It covered 20 countries.
- **v2.3.0**: all 27 EU countries, a seasonal benchmark, checks under other training settings ([protocol](docs/research_protocol_v2_3.md)), a Minnesota BVAR, a global VAR and tuned networks ([protocol](docs/research_protocol_v2_3_extensions.md)), and checks asked for by a critical review ([protocol](docs/research_protocol_v2_3_followup.md)). The paper reports its results.

## Next

- Test a single hypothesis about import partners on monthly data from 1999 to 2009, which no model here has used. This is on hold: in simulations the current design often ends without a clear answer. The results in the paper suggest testing import-weighted against equal-weighted partner inflation, on differences between countries. The test will be published before it is run.
- Repeat the benchmark with inflation data as first published, where it is available.
