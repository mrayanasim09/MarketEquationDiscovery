"""Archive one unmodified Eurostat response, with a record of where it came from.

It parses nothing. Next steps: the ingestion script for the table, src.acquisition.build_manifest and src.validate_v2_inputs.
"""
from __future__ import annotations

import argparse

from src.acquisition.common import (
    V2_RAW,
    download_raw,
    safe_source_id,
    validate_release_date,
    write_acquisition_record,
)

FOLDERS = {"macro": V2_RAW / "macro/official", "trade": V2_RAW / "trade/comext"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", choices=FOLDERS, required=True)
    parser.add_argument("--url", required=True, help="complete query address that returns JSON-stat")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--coverage-description", required=True, help="countries, variables and months requested")
    parser.add_argument("--release-lag-description", required=True)
    parser.add_argument("--license-note", required=True)
    # Checked before the download: a file without a record blocks the next attempt.
    parser.add_argument("--source-release-date", type=validate_release_date, required=True, help="Eurostat's update date, YYYY-MM-DD")
    parser.add_argument("--source-identifier", type=safe_source_id, required=True, help="unique ID for this release")
    args = parser.parse_args()
    destination = FOLDERS[args.table] / f"{args.source_identifier}.json"
    response = download_raw(url=args.url, destination=destination)
    record = write_acquisition_record(
        source_identifier=args.source_identifier, provider="Eurostat", dataset_name=args.dataset_name,
        coverage_description=args.coverage_description, release_lag_description=args.release_lag_description,
        license_note=args.license_note, source_url=args.url, source_release_date=args.source_release_date,
        local_file=destination, response_metadata=response,
    )
    print(f"Saved {destination} and {record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
