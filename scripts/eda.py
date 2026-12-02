import csv
from collections import Counter
from math import isfinite
from pathlib import Path

from src.nodes import screen_data
from src.state import FEATURES


DATASET = Path(__file__).resolve().parents[1] / "data" / "Maternal Health Risk Data Set.csv"


def main() -> None:
    with DATASET.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing_columns = set((*FEATURES, "RiskLevel")).difference(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"Kolom CSV tidak ditemukan: {', '.join(sorted(missing_columns))}")
        rows = list(reader)

    classes = Counter(row["RiskLevel"] for row in rows)
    duplicates = len(rows) - len({tuple(row[column] for column in (*FEATURES, "RiskLevel")) for row in rows})
    field_errors: Counter[str] = Counter()
    valid_count = 0
    print(f"Jumlah baris: {len(rows)} | Duplikat persis: {duplicates}")
    print(f"Distribusi RiskLevel: {dict(classes)}")
    print("Rentang observasi CSV (min–maks), termasuk baris yang gagal skrining:")
    for field in FEATURES:
        observations = []
        for row in rows:
            try:
                value = float(row[field])
            except (TypeError, ValueError):
                continue
            if isfinite(value):
                observations.append(value)
        observed = f"{min(observations):g}–{max(observations):g}" if observations else "—"
        print(f"  {field}: {observed}")

    for row in rows:
        result = screen_data({"raw_vitals": row})
        valid_count += result["is_valid"]
        field_errors.update(result["validation_errors"].keys())

    print(f"Lolos skrining: {valid_count} | Gagal: {len(rows) - valid_count}")
    print(f"Jumlah kesalahan menurut kolom: {dict(field_errors)}")


if __name__ == "__main__":
    main()
