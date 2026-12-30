# Submission checklist

- [x] Paper updated with the results of all six runs
- [x] Code, including commits `e2d697c`, `2cbafec`, `fa460ae` and `519e1dd`, pushed to the public repository and merged without squashing
- [ ] SSRN entry corrected (`where_to_submit.md`)
- [ ] Disclosures that [Wiley's guidelines](https://authorservices.wiley.com/ethics-guidelines/index.html) require added to the Declarations of the journal copy
- [x] Result files of all six runs attached (names in `docs/REPRODUCIBILITY.md`) to the v2.3.0 release on GitHub
- [x] Reference list checked against Crossref, arXiv and publisher pages
- [ ] Suggested reviewers listed
- [x] Author contributions, data availability and cover letter included

Build the LaTeX, PDF and Word copies from the repo root:

```bash
.venv/bin/python paper/build.py
```
