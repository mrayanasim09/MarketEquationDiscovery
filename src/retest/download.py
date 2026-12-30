"""Download Eurostat data for the retest into data/raw/retest, apart from the locked v2 files."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.acquisition.common import download_raw, sha256
from src.config import DATA_RAW
from src.ingestion.macro_ingest import EUROSTAT_TO_ISO3, ordered_categories

FOLDER = DATA_RAW / "retest"
API = "https://ec.europa.eu/eurostat/api"
TRADE_CODES = [code for code in EUROSTAT_TO_ISO3 if code != "EL"]  # Comext writes Greece as GR, HICP as EL
PRICES = {"core": ("TOT_X_NRG_FOOD", "HICP_CORE_INDEX"), "headline": ("CP00", "HICP_CP00_INDEX")}
FIRST_ALLOWED = "2010-01"  # 1999-2009 stays closed until the test is frozen (design, B7)


def query(path: str, first: str, last: str, **filters: object) -> str:
    terms = [f"{k}={v}" for k, value in filters.items() for v in (value if isinstance(value, list) else [value])]
    return f"{API}/{path}?{'&'.join([*terms, f'sinceTimePeriod={first}', f'untilTimePeriod={last}'])}"


def queries(first: str, last: str) -> dict[str, str]:
    if first < FIRST_ALLOWED:
        raise SystemExit("Data before 2010 stays closed until the test is frozen.")
    comext = "comext/dissemination/statistics/1.0/data/DS-045409"
    goods = dict(freq="M", product="TOTAL", flow=2, indicators="VALUE_IN_EUROS")
    hicp = "dissemination/statistics/1.0/data/prc_hicp_midx"
    geo = [code for code in EUROSTAT_TO_ISO3 if code != "GR"]
    result = {name: query(hicp, first, last, geo=geo, unit="I15", coicop=code) for name, (code, _) in PRICES.items()}
    for reporter in TRADE_CODES:  # one exporter at a time, because Eurostat times out on more
        partners = [code for code in TRADE_CODES if code != reporter]
        result[f"exports_{reporter}"] = query(comext, first, last, reporter=reporter, partner=partners, **goods)
    return result


def table(dataset: dict) -> pd.DataFrame:
    """One row per published value of a JSON-stat dataset, with its category codes."""
    codes = [ordered_categories(dataset, name) for name in dataset["id"]]
    where = np.unravel_index([int(i) for i in dataset["value"]], dataset["size"])
    rows = {name: np.array(code)[index] for name, code, index in zip(dataset["id"], codes, where)}
    return pd.DataFrame({**rows, "value": list(dataset["value"].values())})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default="2010-01")
    parser.add_argument("--last", default="2025-12")
    args = parser.parse_args()

    def fetch(item: tuple[str, str]) -> tuple[pd.DataFrame, dict]:
        name, url = item
        path = FOLDER / f"{name}_{args.first}_{args.last}.json"
        if not path.exists():
            download_raw(url=url, destination=path)
        dataset = json.loads(path.read_text())
        rows = table(dataset)
        if not rows.time.between(args.first, args.last).all():
            raise ValueError(f"{name} contains months outside {args.first} to {args.last}")
        return rows, {"file": path.name, "url": url, "sha256": sha256(path), "source_updated": dataset.get("updated")}

    with ThreadPoolExecutor(3) as pool:
        tables, sources = zip(*pool.map(fetch, queries(args.first, args.last).items()))
    trade = pd.concat(tables[len(PRICES):])
    pd.DataFrame({
        "exporter": trade.reporter.map(EUROSTAT_TO_ISO3), "importer": trade.partner.map(EUROSTAT_TO_ISO3),
        "observation_period": trade.time, "trade_value": trade.value,
    }).to_csv(FOLDER / "trade.csv", index=False)
    for (name, (_, variable)), prices in zip(PRICES.items(), tables):
        pd.DataFrame({
            "entity_id": prices.geo.map(EUROSTAT_TO_ISO3), "observation_date": prices.time + "-01",
            "variable": variable, "value": prices.value,
        }).to_csv(FOLDER / f"{name}_prices.csv", index=False)
    (FOLDER / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(f"{len(trade):,} trade values and {sum(map(len, tables[:len(PRICES)])):,} price values in {FOLDER}")


if __name__ == "__main__":
    main()
