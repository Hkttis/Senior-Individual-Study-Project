"""Read English display names from the author's verified country checklist."""

import csv
from pathlib import Path


COUNTRY_NAMES_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "Western_Han_Western_Regions_Name_Checklist_FINAL.csv"
)
CHINESE_COLUMN = "Historical Name in Chinese"
ENGLISH_COLUMN = "English Name in Yu (2006)"


def load_country_display_names(path: Path, vertices: list[str] | None = None) -> dict[str, str]:
    names = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {CHINESE_COLUMN, ENGLISH_COLUMN}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Country checklist is missing required columns: {sorted(missing)}")
        for row in reader:
            key = (row[CHINESE_COLUMN] or "").strip()
            value = (row[ENGLISH_COLUMN] or "").strip()
            if not key or not value or key in names:
                raise ValueError(f"Empty or duplicate country display-name entry: {key!r}")
            names[key] = value
    if vertices is not None:
        expected = set(vertices)
        if names.keys() != expected:
            missing = sorted(expected - names.keys())
            extra = sorted(names.keys() - expected)
            raise ValueError(f"Country display names do not match model nodes: missing={missing}, extra={extra}")
    return names
