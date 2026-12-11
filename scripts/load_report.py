"""Summarize scripts/load_test.sh results: p50, p95, error rate, and throughput per load level.

    uv run --no-sync python -m scripts.load_report before after
"""
import csv
import sys
from pathlib import Path

RESULTS = Path("evals/results/load")
ROWS = ["1 chat", "2 confirm", "4 plan ready after confirm", "5 whole flow"]


def level(label: str, users: int) -> dict[str, dict[str, str]]:
    path = RESULTS / f"{label}-{users}_stats.csv"
    return {row["Name"]: row for row in csv.DictReader(path.open())} if path.exists() else {}


def main() -> None:
    print("| Run | Travelers | Step | Requests | Failures | p50 ms | p95 ms | Requests/s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for label in sys.argv[1:]:
        for users in (10, 25, 50):
            stats = level(label, users)
            for name in ROWS:
                row = stats.get(name)
                if row:
                    print(f"| {label} | {users} | {name} | {row['Request Count']} | {row['Failure Count']} | "
                          f"{row['50%']} | {row['95%']} | {float(row['Requests/s']):.2f} |")


if __name__ == "__main__":
    main()
