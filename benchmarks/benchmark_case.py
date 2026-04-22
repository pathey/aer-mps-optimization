#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister
from qiskit.circuit.library import RealAmplitudes
from qiskit_aer import AerSimulator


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


def build_circuit(args: argparse.Namespace) -> QuantumCircuit:
    if args.circuit_type == "ghz_chain":
        return build_ghz_chain(args.qubits)
    if args.circuit_type == "iser_vqe_pairwise":
        return build_iser_vqe_pairwise(
            n_qubits=args.qubits,
            reps=args.reps,
            theta_range=args.theta_range,
            initial=args.initial,
            last_layer=args.last_layer,
            seed=args.seed,
        )
    raise ValueError(f"Unsupported circuit type: {args.circuit_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one benchmark case in one Aer environment.")
    parser.add_argument("--circuit-type", required=True, choices=["ghz_chain", "iser_vqe_pairwise"])
    parser.add_argument("--qubits", type=int, required=True)
    parser.add_argument("--reps", type=int, default=0)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--theta-range", type=float, default=2 * np.pi)
    parser.add_argument("--initial", type=str, default="uniform")
    parser.add_argument("--last-layer", action="store_true")
    parser.add_argument("--method", type=str, default="matrix_product_state")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    total_start = time.perf_counter()

    build_start = time.perf_counter()
    qc = build_circuit(args)
    build_end = time.perf_counter()

    simulator = AerSimulator(method=args.method, seed_simulator=args.seed)

    transpile_start = time.perf_counter()
    tqc = qc
    transpile_end = time.perf_counter()

    run_start = time.perf_counter()
    result = simulator.run(tqc, shots=args.shots).result()
    run_end = time.perf_counter()

    total_end = time.perf_counter()

    counts = result.get_counts()

    payload = {
        "label": args.label,
        "circuit_type": args.circuit_type,
        "qubits": args.qubits,
        "reps": args.reps,
        "shots": args.shots,
        "seed": args.seed,
        "theta_range": args.theta_range,
        "initial": args.initial,
        "last_layer": args.last_layer,
        "method": args.method,
        "build_time_sec": build_end - build_start,
        "transpile_time_sec": transpile_end - transpile_start,
        "run_time_sec": run_end - run_start,
        "total_time_sec": total_end - total_start,
        "circuit_depth": qc.depth(),
        "circuit_size": qc.size(),
        "transpiled_depth": tqc.depth(),
        "transpiled_size": tqc.size(),
        "counts": counts,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
