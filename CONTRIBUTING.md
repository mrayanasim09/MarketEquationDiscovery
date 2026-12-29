# Contributing

This repository holds the code and data for a research paper, so changes that affect its results need a discussion first. Please open an issue before starting work on one.

## Reporting a problem

Open an issue with the command you ran, the error message, your operating system and your Python version.

## Sending a change

1. Fork the repository and create a branch.
2. Run the tests: `python -m pytest`.
3. Run the style check that GitHub uses: `ruff check src tests paper --select=E,F,W,I --ignore=E501,E701,E702`.
4. If you changed the models or the data, commit and then run `python -m src.models.v2_2.run --trial FOLDER`, which uses two seeds.
5. Open a pull request that says what changed and why.
