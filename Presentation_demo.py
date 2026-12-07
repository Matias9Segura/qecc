from __future__ import annotations
from mqt.qecc.cc_decoder import HexagonalColorCode, decoder
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def part1_lights_out(distance: int = 5, p: float = 0.12, seed: int = 16) -> None:
    """Show one decoding run in Lights Out vocabulary."""
    code = HexagonalColorCode(distance=distance)
    code.compute_logical()
    n, n_faces = code.n, code.H.shape[0]
    print(f"--- Part 1: Lights Out on the d={distance} color code ---")
    print(f"switches (qubits/vertices): {n}   lights (checks/faces): {n_faces}\n")

    # Initial light configuration (the syndrome)
    rng = np.random.default_rng(seed)
    error = (rng.random(n) < p).astype(int)
    syndrome = code.get_x_syndrome(error.astype(np.int8))
    lights = [bool(b) for b in syndrome]
    print(f"Hidden error (flipped qubits): {np.flatnonzero(error).tolist()}")
    print(f"Lights that are ON (syndrome):  {np.flatnonzero(syndrome).tolist()}\n")

    # Which switches touch which lights
    lo = decoder.LightsOut(code.faces_to_qubits, code.qubits_to_faces)
    for light in np.flatnonzero(syndrome)[:3]:
        print(f"  light {light} is toggled by switches {lo.lights_to_switches[light]}")

    # MaxSAT
    lo.preconstruct_z3_instance()
    estimate, solved, t = lo.solve(lights)
    presses = np.flatnonzero(estimate).tolist()
    print(f"\nMaxSAT solution (switches to press): {presses}   [{t * 1e3:.2f} ms, solved={solved}]")

    # Verify: pressing those switches turns every light off
    leftover = (code.H @ np.array(estimate) + syndrome) % 2
    print(f"Lights still on after pressing:       {np.flatnonzero(leftover).tolist()}  (empty = solved)")
    print(f"Weight: hidden error = {error.sum()}, decoder estimate = {sum(estimate)} (fewest switches possible; need not equal the hidden error)")

    residual = (error + np.array(estimate)) % 2
    logical_error = bool((code.L @ residual % 2).any())
    print(f"Logical error after correction:       {logical_error}\n")


def part2_runtime(distances: list[int], sims: int) -> None:
    """Measure Z3 solve time vs distance and physical error rate."""
    print("--- Part 2: MaxSAT (Z3) runtime ---")
    rates = [0.01, 0.05, 0.10]
    solve_ms = {p: [] for p in rates}
    print(f"{'d':>3} {'qubits':>7} {'p':>6} {'precompute ms':>14} {'solve ms':>10} {'LER':>7}")
    for d in distances:
        code = HexagonalColorCode(distance=d)
        code.compute_logical()
        for p in rates:
            r = decoder.simulate_error_rate(code, p, sims)
            solve_ms[p].append(r["avg_solve_time"] * 1e3)
            print(f"{d:>3} {code.n:>7} {p:>6} {r['preconstr_time'] * 1e3:>14.1f} "
                  f"{r['avg_solve_time'] * 1e3:>10.2f} {r['logical_error_rates'][0]:>7.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for p in rates:
        ax.plot(distances, solve_ms[p], marker="o", label=f"p = {p}")
    ax.set_xlabel("Code distance d")
    ax.set_ylabel("Average solve time (ms)")
    ax.set_title("Z3 MaxSAT decoding time")
    ax.set_xticks(distances)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("runtime_vs_distance.png", dpi=200)
    print("\nSaved plot: runtime_vs_distance.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000, help="samples per data point")
    ap.add_argument("--max-distance", type=int, default=11)
    args = ap.parse_args()
    part1_lights_out()
    part2_runtime(list(range(3, args.max_distance + 1, 2)), args.sims)
