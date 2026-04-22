#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def config_get(
    cli_value,
    config: dict[str, Any],
    section: str,
    key: str,
    default=None,
):
    if cli_value is not None:
        return cli_value
    return config.get(section, {}).get(key, default)


@dataclass
class SummaryRow:
    circuit_type: str
    qubits: int
    reps: int
    shots: int
    initial: str
    last_layer: bool
    method: str
    trials: int

    exact_match_count: int
    exact_match_fraction: float
    mean_counts_l1_distance: float
    max_counts_l1_distance: float

    baseline_run_mean_sec: float
    baseline_run_std_sec: float
    modified_run_mean_sec: float
    modified_run_std_sec: float

    baseline_total_mean_sec: float
    baseline_total_std_sec: float
    modified_total_mean_sec: float
    modified_total_std_sec: float

    run_speedup_mean: float
    run_speedup_std: float
    total_speedup_mean: float
    total_speedup_std: float


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def to_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def group_rows(rows: list[dict[str, str]]) -> dict[tuple, list[dict[str, str]]]:
    grouped: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            row["circuit_type"],
            int(row["qubits"]),
            int(row["reps"]),
            int(row["shots"]),
            row["initial"],
            to_bool(row["last_layer"]),
            row["method"],
        )
        grouped[key].append(row)
    return grouped


def summarize_group(key: tuple, rows: list[dict[str, str]]) -> SummaryRow:
    circuit_type, qubits, reps, shots, initial, last_layer, method = key

    exact_matches = [to_bool(r["exact_counts_match"]) for r in rows]
    l1_distances = [to_float(r, "counts_l1_distance") for r in rows]

    baseline_run = [to_float(r, "baseline_run_time_sec") for r in rows]
    modified_run = [to_float(r, "modified_run_time_sec") for r in rows]
    baseline_total = [to_float(r, "baseline_total_time_sec") for r in rows]
    modified_total = [to_float(r, "modified_total_time_sec") for r in rows]
    run_speedups = [to_float(r, "run_speedup") for r in rows if math.isfinite(to_float(r, "run_speedup"))]
    total_speedups = [to_float(r, "total_speedup") for r in rows if math.isfinite(to_float(r, "total_speedup"))]

    exact_match_count = sum(1 for x in exact_matches if x)

    return SummaryRow(
        circuit_type=circuit_type,
        qubits=qubits,
        reps=reps,
        shots=shots,
        initial=initial,
        last_layer=last_layer,
        method=method,
        trials=len(rows),

        exact_match_count=exact_match_count,
        exact_match_fraction=exact_match_count / len(rows),
        mean_counts_l1_distance=safe_mean(l1_distances),
        max_counts_l1_distance=max(l1_distances),

        baseline_run_mean_sec=safe_mean(baseline_run),
        baseline_run_std_sec=safe_std(baseline_run),
        modified_run_mean_sec=safe_mean(modified_run),
        modified_run_std_sec=safe_std(modified_run),

        baseline_total_mean_sec=safe_mean(baseline_total),
        baseline_total_std_sec=safe_std(baseline_total),
        modified_total_mean_sec=safe_mean(modified_total),
        modified_total_std_sec=safe_std(modified_total),

        run_speedup_mean=safe_mean(run_speedups),
        run_speedup_std=safe_std(run_speedups),
        total_speedup_mean=safe_mean(total_speedups),
        total_speedup_std=safe_std(total_speedups),
    )


def write_summary_csv(rows: list[SummaryRow], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_summary(rows: list[SummaryRow]) -> None:
    if not rows:
        print("No summary rows to report.")
        return

    run_speedups = [r.run_speedup_mean for r in rows if math.isfinite(r.run_speedup_mean)]
    total_speedups = [r.total_speedup_mean for r in rows if math.isfinite(r.total_speedup_mean)]
    exact_fracs = [r.exact_match_fraction for r in rows]

    print("\n=== Aggregate Summary ===")
    print(f"parameter_groups        : {len(rows)}")
    print(f"mean_exact_match_frac   : {statistics.mean(exact_fracs):.6f}")

    if run_speedups:
        print(f"mean_run_speedup        : {statistics.mean(run_speedups):.6f}x")
        print(f"median_run_speedup      : {statistics.median(run_speedups):.6f}x")
        print(f"best_run_speedup        : {max(run_speedups):.6f}x")
        print(f"worst_run_speedup       : {min(run_speedups):.6f}x")

    if total_speedups:
        print(f"mean_total_speedup      : {statistics.mean(total_speedups):.6f}x")
        print(f"median_total_speedup    : {statistics.median(total_speedups):.6f}x")

    print("\nPer-group summary:")
    for row in rows:
        print(
            f"type={row.circuit_type} "
            f"q={row.qubits:>3} reps={row.reps:>2} shots={row.shots:>5} "
            f"initial={row.initial:<7} last_layer={str(row.last_layer):<5} "
            f"match={row.exact_match_fraction:.2f} "
            f"l1_mean={row.mean_counts_l1_distance:.6f} "
            f"run_speedup={row.run_speedup_mean:.3f}x "
            f"total_speedup={row.total_speedup_mean:.3f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze raw benchmark comparison CSV.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    input_csv = config_get(args.input_csv, config, "paths", "raw_output_csv")
    output_csv = config_get(args.output_csv, config, "paths", "summary_output_csv")

    if input_csv is None or output_csv is None:
        raise ValueError("Missing input/output CSV paths. Check config or CLI arguments.")

    input_csv = Path(input_csv)
    output_csv = Path(output_csv)

    rows = read_csv_rows(input_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {input_csv}")

    grouped = group_rows(rows)
    summary_rows = [summarize_group(key, grouped_rows) for key, grouped_rows in sorted(grouped.items())]

    write_summary_csv(summary_rows, output_csv)
    print_summary(summary_rows)
    print(f"\nSaved summary CSV to {output_csv}")


if __name__ == "__main__":
    main()
