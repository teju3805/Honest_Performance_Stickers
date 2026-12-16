"""
Fast QAOA simulation for weighted Max-Cut.

Same conventions as qaoa_depth_runner.py (HybridQ):

    |psi(gammas, betas)> = prod_l exp(-i beta_l sum_k X_k) exp(-i gamma_l C) H^n |0>

with C(x) the weighted cut value of bitstring x, character u of the
bitstring being qubit u (qubit u = bit n-1-u of the state index).

Why this exists: qaoa_depth_runner.calculate_expected_cut loops over every
bitstring in Python, which is fine at 8 nodes and far too slow at 20
(about a million bitstrings per evaluation). This module precomputes the
cut table once per graph and applies the circuit with array operations.

HybridQ stays the reference simulator: tests/test_fast_qaoa.py checks this
module against HybridQ's statevector to machine precision, and
optimizer_runner re-validates the final angles of every small run with
HybridQ.

Two interchangeable engines:
  - "c"     native/libqaoa_kernel.so (build with `python fast_qaoa.py --build`)
  - "numpy" pure NumPy, used automatically when the library is missing
Both produce identical results (checked by the tests).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from loader import Graph

HERE = Path(__file__).resolve().parent
NATIVE_DIR = HERE / "native"
LIB_NAME = "libqaoa_kernel.so" if sys.platform != "win32" else "qaoa_kernel.dll"
LIB_PATH = NATIVE_DIR / LIB_NAME

MAX_QUBITS = 26


def build_kernel(verbose: bool = True) -> bool:
    """Compile the C kernel with gcc. Returns True on success."""
    source = NATIVE_DIR / "qaoa_kernel.c"
    command = [
        "gcc", "-O3", "-fopenmp", "-shared", "-fPIC",
        str(source), "-o", str(LIB_PATH), "-lm",
    ]
    try:
        subprocess.run(command, check=True, capture_output=not verbose)
    except (OSError, subprocess.CalledProcessError) as error:
        if verbose:
            print(f"Kernel build failed ({error}); the NumPy engine will be used.")
        return False
    _load_library.cache_clear()
    return True


@lru_cache(maxsize=1)
def _load_library():
    if os.environ.get("HPS_FORCE_NUMPY") == "1" or not LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(LIB_PATH))
    except OSError:
        return None
    lib.qaoa_state.restype = ctypes.c_double
    lib.qaoa_state.argtypes = [
        ctypes.c_int, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def available_engine() -> str:
    return "c" if _load_library() is not None else "numpy"


def cut_table(graph: Graph) -> np.ndarray:
    """Cut value of every bitstring, indexed like the statevector."""
    n = graph.n
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits is above the {MAX_QUBITS}-qubit limit.")
    index = np.arange(1 << n, dtype=np.int64)
    bits = [((index >> (n - 1 - q)) & 1).astype(np.int8) for q in range(n)]
    cuts = np.zeros(1 << n, dtype=np.float64)
    for u, v, weight in graph.edges:
        cuts += float(weight) * (bits[u] ^ bits[v])
    return cuts


def index_to_bitstring(index: int, n: int) -> str:
    return format(int(index), f"0{n}b")


class MaxCutQAOA:
    """QAOA simulator for one graph. Precomputes the cut table once."""

    def __init__(self, graph: Graph, engine: str | None = None):
        self.graph = graph
        self.n = graph.n
        self.dim = 1 << graph.n
        self.cuts = cut_table(graph)
        self.optimum = float(self.cuts.max())
        self.optimal_mask = np.isclose(self.cuts, self.optimum, rtol=0, atol=1e-9)

        levels, inverse = np.unique(self.cuts, return_inverse=True)
        self.cut_levels = levels.astype(np.float64)
        self.cut_index = inverse.astype(np.int32)

        if engine is None:
            engine = available_engine()
        if engine == "c" and _load_library() is None:
            raise RuntimeError("C engine requested but the kernel is not built.")
        if engine not in ("c", "numpy"):
            raise ValueError("engine must be 'c' or 'numpy'")
        self.engine = engine

        self._state = np.empty(self.dim, dtype=np.complex128)
        self._phase = np.empty(len(self.cut_levels), dtype=np.complex128)
        self.evaluations = 0

    def clone(self, engine: str) -> "MaxCutQAOA":
        """Same graph and cut table, different engine (used for validation)."""
        other = object.__new__(MaxCutQAOA)
        other.__dict__.update({k: v for k, v in self.__dict__.items()
                               if k not in ("_state", "_phase", "engine", "evaluations")})
        if engine == "c" and _load_library() is None:
            raise RuntimeError("C engine requested but the kernel is not built.")
        other.engine = engine
        other._state = np.empty(self.dim, dtype=np.complex128)
        other._phase = np.empty(len(self.cut_levels), dtype=np.complex128)
        other.evaluations = 0
        return other

    # ----------------------------------------------------------------- core
    def _run(self, gammas, betas) -> float:
        gammas = np.ascontiguousarray(gammas, dtype=np.float64)
        betas = np.ascontiguousarray(betas, dtype=np.float64)
        if gammas.shape != betas.shape or gammas.ndim != 1 or len(gammas) == 0:
            raise ValueError("gammas and betas must be equal-length, non-empty 1-D arrays")
        self.evaluations += 1

        if self.engine == "c":
            lib = _load_library()
            return float(lib.qaoa_state(
                self.n, self.dim,
                self.cut_index.ctypes.data, self.cut_levels.ctypes.data,
                len(self.cut_levels), self.cuts.ctypes.data,
                len(gammas), gammas.ctypes.data, betas.ctypes.data,
                self._state.ctypes.data, self._phase.ctypes.data,
            ))

        state = self._state
        state.fill(1.0 / np.sqrt(self.dim))
        shape = [2] * self.n
        for gamma, beta in zip(gammas, betas):
            state *= np.exp(-1j * gamma * self.cut_levels)[self.cut_index]
            c, s = np.cos(beta), -1j * np.sin(beta)
            view = state.reshape(shape)
            for axis in range(self.n):
                a = np.take(view, 0, axis=axis)
                d = np.take(view, 1, axis=axis)
                new_a = c * a + s * d
                new_d = s * a + c * d
                index0 = [slice(None)] * self.n
                index1 = [slice(None)] * self.n
                index0[axis] = 0
                index1[axis] = 1
                view[tuple(index0)] = new_a
                view[tuple(index1)] = new_d
        probabilities = state.real ** 2 + state.imag ** 2
        return float(probabilities @ self.cuts)

    def expected_cut(self, gammas, betas) -> float:
        return self._run(gammas, betas)

    def statevector(self, gammas, betas) -> np.ndarray:
        self._run(gammas, betas)
        return self._state.copy()

    # ------------------------------------------------------------ analysis
    def analyse(self, gammas, betas, shots: int = 0, seed: int | None = None) -> dict:
        """
        Expected cut, probability of measuring an optimal cut, and (if
        shots > 0) the best cut among `shots` sampled bitstrings.
        """
        expected = self._run(gammas, betas)
        probabilities = self._state.real ** 2 + self._state.imag ** 2
        total = float(probabilities.sum())
        if not np.isclose(total, 1.0, atol=1e-8):
            raise ValueError(f"Probabilities sum to {total}, not 1.")
        probabilities = probabilities / total

        out = {
            "expected_cut": expected,
            "optimum": self.optimum,
            "expected_ratio": expected / self.optimum if self.optimum > 0 else None,
            "p_optimal": float(probabilities[self.optimal_mask].sum()),
            "most_likely_bitstring": index_to_bitstring(int(np.argmax(probabilities)), self.n),
            "shots": int(shots),
        }

        if shots > 0:
            rng = np.random.default_rng(seed)
            samples = rng.choice(self.dim, size=int(shots), p=probabilities)
            sampled_cuts = self.cuts[samples]
            best = int(samples[np.argmax(sampled_cuts)])
            out.update({
                "best_sampled_cut": float(sampled_cuts.max()),
                "best_sampled_bitstring": index_to_bitstring(best, self.n),
                "best_sampled_ratio": float(sampled_cuts.max()) / self.optimum if self.optimum > 0 else None,
                "shots_at_optimum": int(self.optimal_mask[samples].sum()),
            })
        return out


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Fast QAOA kernel utilities")
    parser.add_argument("--build", action="store_true", help="compile native/qaoa_kernel.c")
    args = parser.parse_args(argv)
    if args.build:
        ok = build_kernel()
        print("engine:", available_engine() if ok else "numpy")
    else:
        print("engine:", available_engine())


if __name__ == "__main__":
    main()
