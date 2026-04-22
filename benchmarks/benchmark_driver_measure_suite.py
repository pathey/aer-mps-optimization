#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any


def load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def config_get(cli_value, config: dict[str, Any], section: str, key: str, default=None):
    if cli_value is not None:
        return cli_value
    return config.get(section, {}).get(key, default)


def normalize_counts(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def l1_distance(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def run_case(
    python_exe: str,
    case_script: str,
    output_json: Path,
    *,
    label: str,
    circuit_type: str,
    qubits: int,
    reps: int,
    shots: int,
    seed: int,
    theta_range: float,
    initial: str,
    last_layer: bool,
    method: str,
    measure_qubits: str,
) -> dict[str, Any]:
    cmd = [
        python_exe,
        case_script,
        "--circuit-type",
        circuit_type,
        "--qubits",
        str(qubits),
        "--reps",
        str(reps),
        "--shots",
        str(shots),
        "--seed",
        str(seed),
        "--theta-range",
        str(theta_range),
        "--initial",
        initial,
        "--method",
        method,
        "--measure-qubits",
        measure_qubits,
        "--label",
        label,
        "--output-json",
        str(output_json),
    ]

    if last_layer:
        cmd.append("--last-layer")

    subprocess.run(cmd, check=True)
    return json.loads(output_json.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one benchmark case in baseline and modified envs.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--baseline-python", default=None)
    parser.add_argument("--modified-python", default=None)
    parser.add_argument("--case-script", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--circuit-type", default=None, choices=["ghz_chain", "iser_vqe_pairwise"])
    parser.add_argument("--qubits", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--theta-range", type=float, default=None)
    parser.add_argument("--initial", default=None)
    parser.add_argument("--last-layer", action="store_true")
    parser.add_argument("--method", default=None)
    parser.add_argument("--measure-qubits", default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    baseline_python = config_get(args.baseline_python, config, "paths", "baseline_python")
    modified_python = config_get(args.modified_python, config, "paths", "modified_python")
    case_script = config_get(args.case_script, config, "paths", "case_script", "benchmark_case_measure_suite.py")
    output_csv = config_get(args.output_csv, config, "paths", "raw_output_csv")

    circuit_type = config_get(args.circuit_type, config, "benchmark", "circuit_types", None)
    if isinstance(circuit_type, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single circuit type, not a list.")

    qubits = config_get(args.qubits, config, "benchmark", "qubits", None)
    if isinstance(qubits, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single qubit count, not a list.")

    reps = config_get(args.reps, config, "benchmark", "reps", 0)
    if isinstance(reps, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single reps value, not a list.")

    shots = config_get(args.shots, config, "benchmark", "shots_list", 1024)
    if isinstance(shots, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single shots value, not a list.")

    seed = args.seed
    if seed is None:
        raise ValueError("--seed is required for benchmark_driver_measure_suite.py")

    theta_range = config_get(args.theta_range, config, "benchmark", "theta_range", 2 * math.pi)
    initial = config_get(args.initial, config, "benchmark", "initials", "uniform")
    if isinstance(initial, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single initial value, not a list.")

    method = config_get(args.method, config, "benchmark", "method", "matrix_product_state")
    measure_qubits = config_get(args.measure_qubits, config, "benchmark", "measure_qubits_list", "all")
    if isinstance(measure_qubits, list):
        raise ValueError("benchmark_driver_measure_suite.py expects a single measure_qubits value, not a list.")

    last_layer = args.last_layer

    if baseline_python is None or modified_python is None or output_csv is None:
        raise ValueError("Missing required path settings. Check config or CLI arguments.")

    tmp_dir = Path("tmp_benchmark")
    tmp_dir.mkdir(exist_ok=True)

    baseline_json = tmp_dir / "baseline.json"
    modified_json = tmp_dir / "modified.json"

    baseline = run_case(
        baseline_python,
        case_script,
        baseline_json,
        label="baseline",
        circuit_type=circuit_type,
        qubits=qubits,
        reps=reps,
        shots=shots,
        seed=seed,
        theta_range=theta_range,
        initial=initial,
        last_layer=last_layer,
        method=method,
        measure_qubits=measure_qubits,
    )

    modified = run_case(
        modified_python,
        case_script,
        modified_json,
        label="modified",
        circuit_type=circuit_type,
        qubits=qubits,
        reps=reps,
        shots=shots,
        seed=seed,
        theta_range=theta_range,
        initial=initial,
        last_layer=last_layer,
        method=method,
        measure_qubits=measure_qubits,
    )

    baseline_counts = baseline["counts"]
    modified_counts = modified["counts"]

    exact_match = baseline_counts == modified_counts
    baseline_probs = normalize_counts(baseline_counts)
    modified_probs = normalize_counts(modified_counts)
    counts_l1 = l1_distance(baseline_probs, modified_probs)

    row = {
        "circuit_type": circuit_type,
        "qubits": qubits,
        "reps": reps,
        "shots": shots,
        "seed": seed,
        "initial": initial,
        "last_layer": last_layer,
        "method": method,
        "measure_qubits_spec": measure_qubits,
        "measured_width": baseline["measured_width"],
        "exact_counts_match": exact_match,
        "counts_l1_distance": counts_l1,
        "baseline_run_time_sec": baseline["run_time_sec"],
        "modified_run_time_sec": modified["run_time_sec"],
        "baseline_total_time_sec": baseline["total_time_sec"],
        "modified_total_time_sec": modified["total_time_sec"],
        "baseline_build_time_sec": baseline["build_time_sec"],
        "modified_build_time_sec": modified["build_time_sec"],
        "baseline_transpile_time_sec": baseline["transpile_time_sec"],
        "modified_transpile_time_sec": modified["transpile_time_sec"],
        "run_speedup": (
            baseline["run_time_sec"] / modified["run_time_sec"]
            if modified["run_time_sec"] > 0
            else math.inf
        ),
        "total_speedup": (
            baseline["total_time_sec"] / modified["total_time_sec"]
            if modified["total_time_sec"] > 0
            else math.inf
        ),
    }

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(json.dumps(row, indent=2))
    if not exact_match:
        print("Warning: counts did not match exactly.")


if __name__ == "__main__":
    main()
