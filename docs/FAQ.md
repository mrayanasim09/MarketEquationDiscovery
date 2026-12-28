# Frequently asked questions

**Why 20 seeds?**
A neural network's error depends on its random starting weights. At h = 1 the GCN's error varies widely between seeds.

**Why does the identity graph beat the trade graphs?**
Mostly because of a coding error. Six trade graphs dropped almost all of each country's own inflation history. The one trade graph that kept it performs almost the same as the identity graph. A corrected run is needed.

**I see convergence warnings. Is something broken?**
No. Some models are fitted on few quarters. If a model cannot be fitted, the benchmark uses the persistence forecast instead.

**How long does a full run take?**
The corrected benchmark (v2.2) takes under an hour on an Apple Silicon laptop. For a quick test with two seeds, run `python -m src.models.v2_2.run --trial FOLDER`. The v2.1 run in the paper took 19.6 hours.

**Can I add a country?**
The country list, data and trade matrices would all have to be rebuilt.
