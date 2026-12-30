# Which file goes where

Do these in order. The paper cites the repository's v2.3.0 release, so publish that first.

## 1. SSRN: revise abstract 7009041

SSRN does not keep the old version, so download the old PDF first if you want a copy. The DOI stays the same.

1. Sign in, open My Papers and click Revise next to 7009041.
2. Remove the old PDF and upload `paper/manuscript.pdf`.
3. Replace the title and the keywords with those in the PDF.
4. Replace the abstract with this text:

> Graph neural networks can use trade links between countries to forecast inflation. We test whether such links help in the 27 European Union countries, with quarterly data and forecast origins from 2017Q1 to 2025Q3. The targets lie two, three and five quarters after the last observed inflation rate. Fifteen model versions (13 variants of three small networks, a global VAR and a network autoregression) are each run with import shares, with equal weights and without links. Adding import shares never lowers the mean absolute error significantly, and in 41 of 45 comparisons the error is higher than without links. The part common to all countries is higher with links in all 45 comparisons. The country-specific part is lower in 35, but equal weights do at least as well in 41, so this gain does not depend on who trades with whom. Simulated panels show that the comparison with no links could not have found a spillover one quarter ahead: with the actual surge of 2021 to 2023 in the sample, links never lower the error significantly, even when a strong spillover is built in. In-sample regressions have more power. Their estimates of the spillover are positive but imprecise, and the regressions were chosen or added after seeing these data. A seasonal autoregression for each country, without links, has a lower error than every network at every horizon, though not significantly.
>
> This version replaces an earlier paper that covered 23 economies with different data. The new results give no support for its advice that central banks should track the structure of trade networks.

## 2. Journal of Forecasting: new submission

Submit at <https://authors.wiley.com/journal/for>. There is no submission fee, reviewers see the author's name, and preprints are allowed ([author guidelines](https://onlinelibrary.wiley.com/page/journal/1099131x/homepage/forauthors.html), read on 2026-12-30).

Before uploading, add the disclosures that [Wiley's guidelines](https://authorservices.wiley.com/ethics-guidelines/index.html) require to the Declarations section of the manuscript, then rebuild it. The paper in this repository does not contain them.

| The form asks for | Use |
|---|---|
| Main Document, LaTeX .tex File | `paper/manuscript.tex` |
| Main Document, LaTeX PDF | `paper/manuscript.pdf` |
| LaTeX Supplementary File | The two images in `paper/figures/` |
| Cover letter | `paper/submission_docs/cover_letter.md`, pasted as text |
| Running title, under 40 characters | Trade networks and inflation forecasts |
| Keywords, up to six | The six on the first page |
| Data availability statement | `paper/submission_docs/data_and_code_availability.md` |
| Funding and conflicts of interest | None |
| ORCID | 0009-0005-7280-730X |

Do not upload `manuscript.docx`, whose tables are harder to read, `submission_checklist.md` or this page. The guidelines give no limit on length or abstract. References can stay as they are for a first submission. The journal wants APA style later, and may then ask for the appendices as separate files.

If it is rejected, *Empirical Economics* is the second choice. Never submit to two journals at once.
