#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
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


def parse_int_list(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one integer.")
    return values


def parse_str_list(text: str) -> list[str]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one value.")
    return values


def parse_bool_list(text: str) -> list[bool]:
    mapping = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}
    values: list[bool] = []
    for item in text.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in mapping:
            raise ValueError(f"Invalid boolean value: {item}")
        values.append(mapping[key])
    if not values:
        raise ValueError("Expected at least one boolean.")
    return values


def build_case_grid(
    circuit_types: list[str],
    qubits: list[int],
    reps: list[int],
    shots_list: list[int],
    repetitions: int,
    initials: list[str],
    last_layer_values: list[bool],
    measure_qubits_list: list[str],
    base_seed: int,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    for circuit_type in circuit_types:
        if circuit_type == "ghz_chain":
            for n_qubits, shots, repetition, measure_qubits in itertools.product(
                qubits, shots_list, range(repetitions), measure_qubits_list
            ):
                seed = base_seed + 100000 * n_qubits + 1000 * shots + 10 * repetition
                cases.append(
                    {
                        "circuit_type": "ghz_chain",
                        "qubits": n_qubits,
                        "reps": 0,
                        "shots": shots,
                        "seed": seed,
                        "initial": "zero",
                        "last_layer": False,
                        "measure_qubits": measure_qubits,
                    }
                )

        elif circuit_type == "iser_vqe_pairwise":
            for n_qubits, rep_count, shots, repetition, initial, last_layer, measure_qubits in itertools.product(
                qubits, reps, shots_list, range(repetitions), initials, last_layer_values, measure_qubits_list
            ):
                seed = (
                    base_seed
                    + 100000 * n_qubits
                    + 1000 * rep_count
                    + 100 * shots
                    + 10 * repetition
                    + (1 if initial == "uniform" else 2)
                    + (5 if last_layer else 0)
                )
                cases.append(
                    {
                        "circuit_type": "iser_vqe_pairwise",
                        "qubits": n_qubits,
                        "reps": rep_count,
                        "shots": shots,
                        "seed": seed,
                        "initial": initial,
                        "last_layer": last_layer,
                        "measure_qubits": measure_qubits,
                    }
                )
        else:
            raise ValueError(f"Unsupported circuit type: {circuit_type}")

    return cases


def run_driver_case(
    *,
    driver_python: str,
    driver_script: str,
    config_path: str | None,
    baseline_python: str,
    modified_python: str,
    case_script: str,
    output_csv: str,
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
) -> None:
    cmd = [
        driver_python,
        driver_script,
        "--baseline-python",
        baseline_python,
        "--modified-python",
        modified_python,
        "--case-script",
        case_script,
        "--output-csv",
        output_csv,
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
    ]

    if config_path is not None:
        cmd.extend(["--config", config_path])
    if last_layer:
        cmd.append("--last-layer")

    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a sweep of benchmark comparisons.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--baseline-python", default=None)
    parser.add_argument("--modified-python", default=None)
    parser.add_argument("--driver-script", default=None)
    parser.add_argument("--case-script", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--circuit-types", type=parse_str_list, default=None)
    parser.add_argument("--qubits", type=parse_int_list, default=None)
    parser.add_argument("--reps", type=parse_int_list, default=None)
    parser.add_argument("--shots-list", type=parse_int_list, default=None)
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--initials", type=parse_str_list, default=None)
    parser.add_argument("--last-layer", type=parse_bool_list, default=None)
    parser.add_argument("--measure-qubits-list", type=parse_str_list, default=None)
    parser.add_argument("--theta-range", type=float, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    baseline_python = config_get(args.baseline_python, config, "paths", "baseline_python")
    modified_python = config_get(args.modified_python, config, "paths", "modified_python")
    driver_script = config_get(args.driver_script, config, "paths", "driver_script", "benchmark_driver_measure_suite.py")
    case_script = config_get(args.case_script, config, "paths", "case_script", "benchmark_case_measure_suite.py")
    output_csv = config_get(args.output_csv, config, "paths", "raw_output_csv")

    circuit_types = config_get(args.circuit_types, config, "benchmark", "circuit_types")
    qubits = config_get(args.qubits, config, "benchmark", "qubits")
    reps = config_get(args.reps, config, "benchmark", "reps", [2, 4, 6])
    shots_list = config_get(args.shots_list, config, "benchmark", "shots_list")
    repetitions = config_get(args.repetitions, config, "benchmark", "repetitions", 5)
    initials = config_get(args.initials, config, "benchmark", "initials", ["uniform"])
    last_layer_values = config_get(args.last_layer, config, "benchmark", "last_layer", [True])
    measure_qubits_list = config_get(args.measure_qubits_list, config, "benchmark", "measure_qubits_list", ["all"])
    theta_range = config_get(args.theta_range, config, "benchmark", "theta_range", 2 * 3.141592653589793)
    method = config_get(args.method, config, "benchmark", "method", "matrix_product_state")
    base_seed = config_get(args.base_seed, config, "benchmark", "base_seed", 1234)

    if baseline_python is None or modified_python is None or output_csv is None:
        raise ValueError("Missing required path settings. Check config or CLI arguments.")
    if circuit_types is None or qubits is None or shots_list is None:
        raise ValueError("Missing required benchmark settings. Check config or CLI arguments.")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cases = build_case_grid(
        circuit_types=circuit_types,
        qubits=qubits,
        reps=reps,
        shots_list=shots_list,
        repetitions=repetitions,
        initials=initials,
        last_layer_values=last_layer_values,
        measure_qubits_list=measure_qubits_list,
        base_seed=base_seed,
    )

    if not cases:
        raise RuntimeError("No benchmark cases generated.")

    total_cases = len(cases)
    for index, case in enumerate(cases, start=1):
        print(
            f"[{index}/{total_cases}] "
            f"type={case['circuit_type']} "
            f"q={case['qubits']} "
            f"reps={case['reps']} "
            f"shots={case['shots']} "
            f"measure={case['measure_qubits']} "
            f"initial={case['initial']} "
            f"last_layer={case['last_layer']} "
            f"seed={case['seed']}"
        )

        run_driver_case(
            driver_python=sys.executable,
            driver_script=driver_script,
            config_path=args.config,
            baseline_python=baseline_python,
            modified_python=modified_python,
            case_script=case_script,
            output_csv=output_csv,
            circuit_type=case["circuit_type"],
            qubits=case["qubits"],
            reps=case["reps"],
            shots=case["shots"],
            seed=case["seed"],
            theta_range=theta_range,
            initial=case["initial"],
            last_layer=case["last_layer"],
            method=method,
            measure_qubits=case["measure_qubits"],
        )

    print(f"\nCompleted sweep. Results saved to {output_csv}")


if __name__ == "__main__":
    main()
