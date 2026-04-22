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
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def config_get(cli_value, config: dict[str, Any], section: str, key: str, default=None):
    if cli_value is not None:
        return cli_value
    return config.get(section, {}).get(key, default)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def to_bool(value: str) -> bool:
    return value.strip().lower() in {'true', '1', 'yes'}


def to_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float('nan')


def safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


@dataclass
class AggregateRow:
    circuit_type: str
    qubits: int
    reps: int
    shots: int
    initial: str
    last_layer: bool
    method: str
    measure_qubits_spec: str
    measured_width: int
    trials: int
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
    exact_match_fraction: float
    mean_counts_l1_distance: float


@dataclass
class PairedRow:
    circuit_type: str
    qubits: int
    reps: int
    shots: int
    initial: str
    last_layer: bool
    method: str
    subset_measure_qubits_spec: str
    subset_measured_width: int
    trials_full: int
    trials_subset: int
    full_baseline_run_mean_sec: float
    full_modified_run_mean_sec: float
    full_run_speedup_mean: float
    subset_baseline_run_mean_sec: float
    subset_modified_run_mean_sec: float
    subset_run_speedup_mean: float
    speedup_gain_over_full: float
    full_baseline_total_mean_sec: float
    full_modified_total_mean_sec: float
    full_total_speedup_mean: float
    subset_baseline_total_mean_sec: float
    subset_modified_total_mean_sec: float
    subset_total_speedup_mean: float
    total_speedup_gain_over_full: float
    subset_vs_full_baseline_run_ratio: float
    subset_vs_full_modified_run_ratio: float
    exact_match_fraction_full: float
    exact_match_fraction_subset: float
    mean_counts_l1_distance_full: float
    mean_counts_l1_distance_subset: float


def aggregate_rows(rows: list[dict[str, str]]) -> dict[tuple, AggregateRow]:
    grouped: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            row['circuit_type'],
            int(row['qubits']),
            int(row['reps']),
            int(row['shots']),
            row['initial'],
            to_bool(row['last_layer']),
            row['method'],
            row.get('measure_qubits_spec', 'all'),
            int(row.get('measured_width', row['qubits'])),
        )
        grouped[key].append(row)

    aggregates: dict[tuple, AggregateRow] = {}
    for key, group in grouped.items():
        circuit_type, qubits, reps, shots, initial, last_layer, method, measure_qubits_spec, measured_width = key
        baseline_run = [to_float(r, 'baseline_run_time_sec') for r in group]
        modified_run = [to_float(r, 'modified_run_time_sec') for r in group]
        baseline_total = [to_float(r, 'baseline_total_time_sec') for r in group]
        modified_total = [to_float(r, 'modified_total_time_sec') for r in group]
        run_speedups = [to_float(r, 'run_speedup') for r in group if math.isfinite(to_float(r, 'run_speedup'))]
        total_speedups = [to_float(r, 'total_speedup') for r in group if math.isfinite(to_float(r, 'total_speedup'))]
        exact_matches = [to_bool(r['exact_counts_match']) for r in group]
        l1_distances = [to_float(r, 'counts_l1_distance') for r in group]

        aggregates[key] = AggregateRow(
            circuit_type=circuit_type,
            qubits=qubits,
            reps=reps,
            shots=shots,
            initial=initial,
            last_layer=last_layer,
            method=method,
            measure_qubits_spec=measure_qubits_spec,
            measured_width=measured_width,
            trials=len(group),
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
            exact_match_fraction=sum(1 for x in exact_matches if x) / len(exact_matches),
            mean_counts_l1_distance=safe_mean(l1_distances),
        )
    return aggregates


def make_paired_rows(aggregates: dict[tuple, AggregateRow]) -> list[PairedRow]:
    by_base_key: dict[tuple, dict[str, AggregateRow]] = defaultdict(dict)
    for key, row in aggregates.items():
        base_key = key[:7]
        by_base_key[base_key][row.measure_qubits_spec] = row

    paired: list[PairedRow] = []
    for base_key in sorted(by_base_key.keys()):
        variants = by_base_key[base_key]
        full = variants.get('all')
        if full is None:
            continue
        for measure_spec, subset in sorted(variants.items()):
            if measure_spec == 'all':
                continue
            paired.append(
                PairedRow(
                    circuit_type=full.circuit_type,
                    qubits=full.qubits,
                    reps=full.reps,
                    shots=full.shots,
                    initial=full.initial,
                    last_layer=full.last_layer,
                    method=full.method,
                    subset_measure_qubits_spec=subset.measure_qubits_spec,
                    subset_measured_width=subset.measured_width,
                    trials_full=full.trials,
                    trials_subset=subset.trials,
                    full_baseline_run_mean_sec=full.baseline_run_mean_sec,
                    full_modified_run_mean_sec=full.modified_run_mean_sec,
                    full_run_speedup_mean=full.run_speedup_mean,
                    subset_baseline_run_mean_sec=subset.baseline_run_mean_sec,
                    subset_modified_run_mean_sec=subset.modified_run_mean_sec,
                    subset_run_speedup_mean=subset.run_speedup_mean,
                    speedup_gain_over_full=subset.run_speedup_mean - full.run_speedup_mean,
                    full_baseline_total_mean_sec=full.baseline_total_mean_sec,
                    full_modified_total_mean_sec=full.modified_total_mean_sec,
                    full_total_speedup_mean=full.total_speedup_mean,
                    subset_baseline_total_mean_sec=subset.baseline_total_mean_sec,
                    subset_modified_total_mean_sec=subset.modified_total_mean_sec,
                    subset_total_speedup_mean=subset.total_speedup_mean,
                    total_speedup_gain_over_full=subset.total_speedup_mean - full.total_speedup_mean,
                    subset_vs_full_baseline_run_ratio=(subset.baseline_run_mean_sec / full.baseline_run_mean_sec if full.baseline_run_mean_sec > 0 else math.nan),
                    subset_vs_full_modified_run_ratio=(subset.modified_run_mean_sec / full.modified_run_mean_sec if full.modified_run_mean_sec > 0 else math.nan),
                    exact_match_fraction_full=full.exact_match_fraction,
                    exact_match_fraction_subset=subset.exact_match_fraction,
                    mean_counts_l1_distance_full=full.mean_counts_l1_distance,
                    mean_counts_l1_distance_subset=subset.mean_counts_l1_distance,
                )
            )
    return paired


def write_csv(rows: list[object], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def print_report(rows: list[PairedRow]) -> None:
    if not rows:
        print('No all-vs-subset pairs found.')
        return

    print('\n=== Full vs Subset A/B Report ===')
    gains = [r.speedup_gain_over_full for r in rows if math.isfinite(r.speedup_gain_over_full)]
    if gains:
        print(f'mean_run_speedup_gain_over_full : {statistics.mean(gains):.6f}x')
        print(f'best_run_speedup_gain_over_full : {max(gains):.6f}x')
        print(f'worst_run_speedup_gain_over_full: {min(gains):.6f}x')

    print('\nPer-pair summary:')
    for r in rows:
        print(
            f'type={r.circuit_type} q={r.qubits:>3} reps={r.reps:>2} shots={r.shots:>6} '
            f'subset={r.subset_measure_qubits_spec:<8} '
            f'full_speedup={r.full_run_speedup_mean:.3f}x '
            f'subset_speedup={r.subset_run_speedup_mean:.3f}x '
            f'gain={r.speedup_gain_over_full:+.3f}x '
            f'baseline_ratio={r.subset_vs_full_baseline_run_ratio:.3f} '
            f'modified_ratio={r.subset_vs_full_modified_run_ratio:.3f}'
        )


def main() -> None:
    parser = argparse.ArgumentParser(description='Create a direct all-vs-subset A/B report from raw benchmark CSV.')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--input-csv', type=Path, default=None)
    parser.add_argument('--output-csv', type=Path, default=None)
    parser.add_argument('--aggregate-output-csv', type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    input_csv = config_get(args.input_csv, config, 'paths', 'raw_output_csv')
    output_csv = config_get(args.output_csv, config, 'paths', 'paired_output_csv', None)
    aggregate_output_csv = config_get(args.aggregate_output_csv, config, 'paths', 'aggregate_output_csv', None)

    if input_csv is None:
        raise ValueError('Missing input CSV path. Check config or CLI arguments.')
    if output_csv is None:
        output_csv = str(Path(input_csv).with_name(Path(input_csv).stem + '_paired_ab.csv'))
    if aggregate_output_csv is None:
        aggregate_output_csv = str(Path(input_csv).with_name(Path(input_csv).stem + '_aggregate.csv'))

    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    aggregate_output_csv = Path(aggregate_output_csv)

    rows = read_csv_rows(input_csv)
    if not rows:
        raise RuntimeError(f'No rows found in {input_csv}')

    aggregates = aggregate_rows(rows)
    aggregate_rows_list = [aggregates[k] for k in sorted(aggregates.keys())]
    paired_rows = make_paired_rows(aggregates)

    write_csv(aggregate_rows_list, aggregate_output_csv)
    if paired_rows:
        write_csv(paired_rows, output_csv)
    print_report(paired_rows)
    print(f'\nSaved aggregate CSV to {aggregate_output_csv}')
    if paired_rows:
        print(f'Saved paired A/B CSV to {output_csv}')


if __name__ == '__main__':
    main()
