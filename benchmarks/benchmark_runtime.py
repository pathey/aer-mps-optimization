#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ClassicalRegister
from qiskit.circuit.library import RealAmplitudes
from qiskit_aer import AerSimulator


def load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def config_get(cli_value, config: dict[str, Any], section: str, key: str, default=None):
    if cli_value is not None:
        return cli_value
    return config.get(section, {}).get(key, default)


@dataclass
class BenchmarkResult:
    circuit_type: str
    qubits: int
    reps: int
    shots: int
    repetition: int
    method: str
    seed: int
    initial: str
    last_layer: bool
    build_time_sec: float
    transpile_time_sec: float
    run_time_sec: float
    total_time_sec: float
    circuit_depth: int
    circuit_size: int
    transpiled_depth: int
    transpiled_size: int


def build_ghz_chain(n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits, n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n_qubits), range(n_qubits))
    return qc


def build_iser_vqe_pairwise(
    n_qubits: int,
    reps: int,
    theta_range: float,
    initial: str,
    last_layer: bool,
    seed: int,
) -> QuantumCircuit:
    if initial == "uniform":
        initial_qc = QuantumCircuit(n_qubits)
        for i in range(n_qubits):
            initial_qc.h(i)
    elif initial == "zero":
        initial_qc = None
    else:
        raise ValueError(f"Unsupported initial state: {initial}")

    qc = RealAmplitudes(
        n_qubits,
        entanglement="pairwise",
        reps=reps,
        skip_final_rotation_layer=not last_layer,
        initial_state=initial_qc,
    )

    n_rot_layers = reps + 1 if last_layer else reps
    rng = np.random.default_rng(seed)
    angles = np.round(
        rng.uniform(-theta_range / 2, theta_range / 2, n_qubits * n_rot_layers),
        2,
    )

    qc = qc.assign_parameters(angles).decompose()
    qc.add_register(ClassicalRegister(n_qubits))
    qc.measure(range(n_qubits), range(n_qubits))
    return qc


def build_circuit(
    circuit_type: str,
    qubits: int,
    reps: int,
    theta_range: float,
    initial: str,
    last_layer: bool,
    seed: int,
) -> QuantumCircuit:
    if circuit_type == "ghz_chain":
        return build_ghz_chain(qubits)
    if circuit_type == "iser_vqe_pairwise":
        return build_iser_vqe_pairwise(qubits, reps, theta_range, initial, last_layer, seed)
    raise ValueError(f"Unsupported circuit type: {circuit_type}")


def run_one_benchmark(
    *,
    circuit_type: str,
    qubits: int,
    reps: int,
    shots: int,
    repetition: int,
    method: str,
    seed: int,
    initial: str,
    last_layer: bool,
    theta_range: float,
) -> BenchmarkResult:
    case_seed = seed + repetition
    total_start = time.perf_counter()

    build_start = time.perf_counter()
    qc = build_circuit(
        circuit_type=circuit_type,
        qubits=qubits,
        reps=reps,
        theta_range=theta_range,
        initial=initial,
        last_layer=last_layer,
        seed=case_seed,
    )
    build_end = time.perf_counter()

    simulator = AerSimulator(method=method, seed_simulator=case_seed)

    transpile_start = time.perf_counter()
    tqc = transpile(qc, simulator)
    transpile_end = time.perf_counter()

    run_start = time.perf_counter()
    result = simulator.run(tqc, shots=shots).result()
    _ = result.get_counts()
    run_end = time.perf_counter()

    total_end = time.perf_counter()

    return BenchmarkResult(
        circuit_type=circuit_type,
        qubits=qubits,
        reps=reps,
        shots=shots,
        repetition=repetition,
        method=method,
        seed=case_seed,
        initial=initial,
        last_layer=last_layer,
        build_time_sec=build_end - build_start,
        transpile_time_sec=transpile_end - transpile_start,
        run_time_sec=run_end - run_start,
        total_time_sec=total_end - total_start,
        circuit_depth=qc.depth(),
        circuit_size=qc.size(),
        transpiled_depth=tqc.depth(),
        transpiled_size=tqc.size(),
    )


def write_csv(results: list[BenchmarkResult], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def print_summary(results: list[BenchmarkResult]) -> None:
    run_times = [r.run_time_sec for r in results]
    total_times = [r.total_time_sec for r in results]

    def mean_std(values: list[float]) -> str:
        if len(values) == 1:
            return f"{values[0]:.6f}"
        return f"{statistics.mean(values):.6f} ± {statistics.stdev(values):.6f}"

    first = results[0]
    print("\n=== Benchmark Summary ===")
    print(f"circuit_type        : {first.circuit_type}")
    print(f"qubits              : {first.qubits}")
    print(f"reps                : {first.reps}")
    print(f"shots               : {first.shots}")
    print(f"method              : {first.method}")
    print(f"initial             : {first.initial}")
    print(f"last_layer          : {first.last_layer}")
    print(f"repetitions         : {len(results)}")
    print(f"run_time_sec        : {mean_std(run_times)}")
    print(f"total_time_sec      : {mean_std(total_times)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-environment benchmark helper.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--circuit-type", default=None, choices=["ghz_chain", "iser_vqe_pairwise"])
    parser.add_argument("--qubits", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--initial", type=str, default=None)
    parser.add_argument("--last-layer", action="store_true")
    parser.add_argument("--theta-range", type=float, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    circuit_types = config_get(args.circuit_type, config, "benchmark", "circuit_types", "ghz_chain")
    if isinstance(circuit_types, list):
        if len(circuit_types) != 1:
            raise ValueError("benchmark_runtime.py expects a single circuit type.")
        circuit_type = circuit_types[0]
    else:
        circuit_type = circuit_types

    qubits = config_get(args.qubits, config, "benchmark", "qubits", 20)
    if isinstance(qubits, list):
        if len(qubits) != 1:
            raise ValueError("benchmark_runtime.py expects a single qubit count.")
        qubits = qubits[0]

    reps = config_get(args.reps, config, "benchmark", "reps", 0)
    if isinstance(reps, list):
        if len(reps) != 1:
            reps = reps[0]

    shots = config_get(args.shots, config, "benchmark", "shots_list", 1024)
    if isinstance(shots, list):
        if len(shots) != 1:
            shots = shots[0]

    method = config_get(args.method, config, "benchmark", "method", "matrix_product_state")
    seed = args.seed if args.seed is not None else config_get(None, config, "benchmark", "base_seed", 1234)

    initial = config_get(args.initial, config, "benchmark", "initials", "uniform")
    if isinstance(initial, list):
        initial = initial[0]

    theta_range = config_get(args.theta_range, config, "benchmark", "theta_range", 2 * np.pi)
    output_csv = args.output_csv

    results: list[BenchmarkResult] = []
    for rep in range(args.repetitions):
        result = run_one_benchmark(
            circuit_type=circuit_type,
            qubits=qubits,
            reps=reps,
            shots=shots,
            repetition=rep,
            method=method,
            seed=seed,
            initial=initial,
            last_layer=args.last_layer,
            theta_range=theta_range,
        )
        results.append(result)
        print(
            f"[rep {rep + 1}/{args.repetitions}] "
            f"build={result.build_time_sec:.6f}s "
            f"transpile={result.transpile_time_sec:.6f}s "
            f"run={result.run_time_sec:.6f}s "
            f"total={result.total_time_sec:.6f}s"
        )

    print_summary(results)

    if output_csv is not None:
        write_csv(results, output_csv)
        print(f"\nSaved CSV results to: {output_csv}")


if __name__ == "__main__":
    main()
