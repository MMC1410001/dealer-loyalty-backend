#!/usr/bin/env python3
"""Find product names that map to more than one product ID.

Usage (from repo root):
  python backend/tests/analyze_product_name_id_duplicates.py
  python backend/tests/analyze_product_name_id_duplicates.py --input "product ids and names.xlsx"
  python backend/tests/analyze_product_name_id_duplicates.py --csv products.csv
  python backend/tests/analyze_product_name_id_duplicates.py --json path/to/file.json

Input file: CSV or Excel (.xlsx/.xls) with columns like baseproduct/baseproduct_id +
            baseProductName/product_name (header names matched case-insensitively).
JSON: list of objects with baseproduct_id + baseProductName (product catalog shape).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "kb" / "product_catalog" / "product_catalog.json"


def clean_name(value: Any) -> str:
    """Strip leading/trailing whitespace and collapse internal runs of spaces."""
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")  # non-breaking space
    return re.sub(r"\s+", " ", text.strip())


def norm_name_key(name: str) -> str:
    return clean_name(name).upper()


def _pick_field(row: Dict[str, Any], *candidates: str) -> str:
    lower_map = {str(k).strip().lower(): k for k in row.keys()}
    for cand in candidates:
        key = lower_map.get(cand.lower())
        if key is not None and row.get(key) not in (None, ""):
            return clean_product_id(row.get(key)) if cand.lower() in {
                "baseproduct_id", "baseproduct", "product_id", "id", "sku"
            } else clean_name(row.get(key))
    return ""


def clean_product_id(value: Any) -> str:
    """Normalize IDs; Excel often stores numeric codes as floats (e.g. 950002.0)."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = clean_name(value)
    if re.fullmatch(r"\d+\.0+", text):
        return text.split(".", 1)[0]
    return text


def load_pairs_from_json(path: Path) -> List[Tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    pairs: List[Tuple[str, str]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        pid = _pick_field(row, "baseproduct_id", "baseproduct", "product_id", "id", "sku")
        pname = _pick_field(row, "baseProductName", "baseproduct_name", "product_name", "name")
        if pid and pname:
            pairs.append((pid, pname))
    return pairs


def load_pairs_from_rows(rows: Iterable[Dict[str, Any]]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for row in rows:
        pid = _pick_field(row, "baseproduct_id", "baseproduct", "product_id", "id", "sku")
        pname = _pick_field(row, "baseProductName", "baseproduct_name", "product_name", "name")
        if pid and pname:
            pairs.append((pid, pname))
    return pairs


def load_pairs_from_csv(path: Path) -> List[Tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"No header row in {path}")
        return load_pairs_from_rows(reader)


def load_pairs_from_excel(path: Path, sheet: str | int | None = 0) -> List[Tuple[str, str]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("Reading Excel requires pandas (pip install pandas openpyxl)") from exc

    df = pd.read_excel(path, sheet_name=sheet, dtype=object)
    if df.empty:
        raise ValueError(f"No rows found in {path}")
    rows = df.where(pd.notna(df), None).to_dict(orient="records")
    return load_pairs_from_rows(rows)


def load_pairs_from_tabular(path: Path) -> List[Tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return load_pairs_from_excel(path)
    if suffix == ".csv":
        return load_pairs_from_csv(path)
    raise ValueError(
        f"Unsupported file type {suffix!r} for {path}. Use .csv, .xlsx, or .xls"
    )


def analyze_pairs(pairs: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    ids_by_name: Dict[str, set[str]] = defaultdict(set)
    display_name: Dict[str, str] = {}

    for pid, pname in pairs:
        key = norm_name_key(pname)
        if not key:
            continue
        ids_by_name[key].add(pid)
        display_name[key] = clean_name(pname)

    duplicates = {
        key: sorted(ids, key=lambda x: (len(x), x))
        for key, ids in ids_by_name.items()
        if len(ids) > 1
    }

    return {
        "total_rows": sum(1 for _ in pairs),
        "unique_names": len(ids_by_name),
        "duplicate_name_count": len(duplicates),
        "duplicates": [
            {
                "product_name": display_name[key],
                "normalized_name": key,
                "product_ids": duplicates[key],
                "id_count": len(duplicates[key]),
            }
            for key in sorted(duplicates.keys())
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="CSV or Excel file with id + name columns")
    parser.add_argument("--csv", type=Path, help="Alias for --input (CSV or Excel)")
    parser.add_argument("--json", type=Path, help="JSON file (catalog-style array)")
    parser.add_argument("--out", type=Path, help="Optional path to write JSON report")
    args = parser.parse_args()

    tabular_path = args.input or args.csv
    if tabular_path:
        pairs = load_pairs_from_tabular(tabular_path)
        source = str(tabular_path)
    elif args.json:
        pairs = load_pairs_from_json(args.json)
        source = str(args.json)
    else:
        pairs = load_pairs_from_json(DEFAULT_CATALOG)
        source = str(DEFAULT_CATALOG)

    report = analyze_pairs(pairs)
    print(f"Source: {source}")
    print(f"Total rows: {report['total_rows']}")
    print(f"Unique product names (after strip/normalize): {report['unique_names']}")
    print(f"Names with multiple product IDs: {report['duplicate_name_count']}")
    print()
    print("product_name | product_ids")
    print("-" * 72)
    for item in report["duplicates"]:
        ids = ", ".join(item["product_ids"])
        print(f"{item['product_name']} | {ids}")

    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote report: {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
