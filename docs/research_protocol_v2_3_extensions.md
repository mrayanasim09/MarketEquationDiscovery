# Protocol v2.3 extensions: Minnesota BVAR, global VAR and tuned networks

This protocol was written on 2026-12-30, before any forecast from these models was computed. One change followed a trial on data from before the test period; see "Checks before the run". It adds to [protocol v2.3](research_protocol_v2_3.md) and changes nothing in it. The v2.3 forecasts, tests and p-values stay as they are.

These are not fresh tests. The test period is the same, and the 27-country results, including the twelve linear models with partner inflation, were known when this was written. The three additions were chosen because the paper listed them as missing.

Every model sees data up to quarter t-1 at origin t, as in v2.3, and uses the same test origins.

## 1. Minnesota BVAR

- A VAR with four lags of inflation in the 27 countries, and a constant.
- Conjugate normal-inverse-Wishart prior. The prior mean is a random walk for each country: 1 on its own first lag and 0 elsewhere.
- The prior variance of the coefficient on lag l of country j is λ² / (l² s_j²), relative to the error variance of the equation. s_j² is the residual variance of an AR(1) for country j. The constant has a flat prior in practice (precision 1e-6).
- The tightness λ is chosen again at every origin. It maximises the marginal likelihood (Giannone, Lenza and Primiceri, 2015) over 30 values, evenly spaced in logs from 0.01 to 2.
- Forecasts iterate the posterior mean.

## 2. Global VAR

- For each country, a regression of inflation and of energy inflation on a constant, their own first lags, and the current and first-lagged foreign averages of both. These are the two inputs that the networks use.
- The foreign average uses import shares from the last four known quarters. The same weights apply to the whole sample at that origin.
- The country models are stacked and solved jointly, then iterated forward (Pesaran, Schuermann and Weiner, 2004).
- Each country model has the same kind of prior as the BVAR: 1 on a variable's own first lag and 0 on everything else, including the foreign averages. Its tightness is chosen per country and origin by the marginal likelihood, over the same 30 values. The prior variance of a coefficient is λ² / s², where s² is the AR(1) residual variance of the variable it multiplies.
- It also runs with equal weights, and without links. Without links it is a separate two-variable VAR for each country.

## 3. Tuned networks

- Both graph networks, with `import_share`, `uniform` and `identity_no_trade`. Each network and graph is tuned separately, so the version without links gets its own best settings.
- Tuning is repeated at every origin and horizon. The last four training origins are held out. The network is trained on origins whose outcomes were known before the first held-out origin, and the settings with the lowest mean absolute error on the held-out origins are chosen, averaged over three seeds (42 to 44).
- The 16 settings combine 10, 30, 100 or 300 steps, hidden size 4 or 16, and a raw or standardised target. The learning rate stays at 0.01.
- The network is then trained on all training origins with the chosen settings and the 20 seeds of v2.3.

## Tests

Diebold-Mariano as in v2.3, with Benjamini-Hochberg at 5% within each family.

- **Links, 18 tests:** `import_share` against no links and against equal weights, for the tuned GCN, the tuned Temporal Graph model and the global VAR, at each horizon.
- **Rivals, 96 tests:** each v2.3 network on each of the eight graphs against the BVAR and against the global VAR with import shares, at each horizon.

The new comparisons have families of their own because the v2.3 families were fixed earlier. The paper will also say whether any conclusion changes when the rivals family is adjusted together with the 432 secondary tests.

## How the results will be read

1. **Trade links help a model** if `import_share` has a lower error than no links, with an adjusted p-value below 0.05 in the links family. The finding is called robust only if the adjusted p-value is also below 0.05 with fixed-smoothing critical values.
2. **Trade weights matter for a model** under the same rule, against equal weights.
3. If the global VAR gains from trade links and the networks do not, the paper says so, and limits its conclusion to the networks.
4. If nothing is significant, the paper reports no evidence that links help and does not claim that they have no effect.

Everything is reported, including the settings that tuning chose, the values of λ, failed fits and exploding forecasts. No setting will be changed after a test-period error has been read.

## Checks before the run

The code may be tried on the calibration origins (2015Q1 to 2016Q4), whose outcomes end before the test period. On the test period, a trial reads only completeness and failed fits.

**One change was made after such a trial.** The first version of the global VAR used least squares. On the calibration origins it was unstable with links: single errors reached 18 points with import shares and 56 with equal weights, against 6 without links. That would have tested the estimation method and not the links, so the prior above replaced it. No test-period forecast had been computed.

## Known limits

- At the first test origins there are 23 quarters of inflation. The BVAR loses four to its lags, and the global VAR has seven coefficients per equation with links and three without.
- Little data is available for tuning before 2017, and inflation was low and stable then. The chosen settings may suit the 2022 surge badly.
- The other learned models are not tuned.
- The global VAR has two variables and no common factor such as the oil price. Published versions usually have more.

## Status

Run once on 2026-12-30 from commit `2cbafec`. Section 5.7 of the paper reports the results.

## Running it

```bash
.venv/bin/python -m src.models.v2_2.extensions   # writes experiments/results/v2_3_extensions/
```
