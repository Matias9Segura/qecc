from __future__ import annotations
from itertools import product
from mqt.qecc.cc_decoder import HexagonalColorCode, decoder
import numpy as np

code = HexagonalColorCode(distance=3)
code.compute_logical()
H, n, n_faces = code.H, code.n, code.H.shape[0]
FACE_COLORS = ["face 0", "face 1", "face 2"]

print("=== The Steane code as a Lights Out puzzle ===\n")
print(f"{n} qubits = {n} switches,  {n_faces} faces = {n_faces} lights\n")
print("Check matrix H (rows = lights, columns = switches):")
print(H, "\n")
for f in range(n_faces):
    print(f"  light {f} is toggled by switches {sorted(code.faces_to_qubits[f])}")

lo = decoder.LightsOut(code.faces_to_qubits, code.qubits_to_faces)
lo.preconstruct_z3_instance()


def idx(a) -> list[int]:
    return [int(i) for i in np.flatnonzero(a)]


def syndrome_of(switches: np.ndarray) -> tuple[int, ...]:
    return tuple(int(b) for b in code.get_x_syndrome(switches))

print("\n")
print(f"{'error on':>9} | {'lights ON':<10} | {'MaxSAT presses':<15} | logical error?")
for q in range(n):
    e = np.zeros(n, dtype=int)
    e[q] = 1
    s = syndrome_of(e)
    est, ok, _ = lo.solve([bool(b) for b in s])
    residual = (e + np.array(est)) % 2
    bad = bool((code.L @ residual % 2).any())
    print(f"{'qubit ' + str(q):>9} | {str(idx(s)):<10} | "
          f"{str(idx(est)):<15} | {bad}")
