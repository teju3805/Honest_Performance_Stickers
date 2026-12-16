"""
Density-matrix QAOA with the same noise model as noise_runner.py.

noise_runner.py builds the QAOA circuit of qaoa_depth_runner.py and calls
HybridQ's add_depolarizing_noise(circuit, p, where="after"), which places a
GlobalDepolarizingChannel after every gate, on that gate's qubits Q:

    rho -> (1 - p) rho + p * (I_Q / 2^|Q|)  (x)  Tr_Q(rho)

This module applies the identical gate sequence (H on every qubit; per
edge CX(u,v), RZ(v, -gamma*w), CX(u,v); RX(2*beta) on every qubit) and the
identical channel after each gate, with NumPy tensor operations instead of
HybridQ's general-purpose simulator. tests/test_noisy_dm.py checks it
against HybridQ. Intended for small graphs (8 nodes: 2^16 entries).
"""

from __future__ import annotations

import numpy as np

from fast_qaoa import cut_table
from loader import Graph

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _rx(theta):
    c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
    return np.array([[c, s], [s, c]], dtype=complex)


def _rz(theta):
    return np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)


class NoisyQAOA:
    def __init__(self, graph: Graph, noise: float):
        if not 0.0 <= noise <= 1.0:
            raise ValueError("noise must be in [0, 1]")
        if graph.n > 11:
            raise ValueError("density-matrix simulation is limited to 11 qubits here")
        self.graph, self.n, self.noise = graph, graph.n, float(noise)
        self.dim = 1 << graph.n
        self.cuts = cut_table(graph)
        self.optimum = float(self.cuts.max())
        index = np.arange(self.dim)
        self._bit = [((index >> (self.n - 1 - q)) & 1) for q in range(self.n)]
        self.evaluations = 0

    # rho is kept as a tensor with 2n axes: rows 0..n-1, columns n..2n-1
    def _unitary1(self, rho, U, q):
        n = self.n
        rho = np.moveaxis(np.tensordot(U, rho, axes=([1], [q])), 0, q)
        rho = np.moveaxis(np.tensordot(rho, U.conj().T, axes=([n + q], [0])), -1, n + q)
        return rho

    def _depolarize(self, rho, qubits):
        p = self.noise
        if p == 0.0:
            return rho
        n = self.n
        reduced = rho
        # partial trace over the gate's qubits (highest axis first keeps indices valid)
        axes = sorted(qubits, reverse=True)
        for q in axes:
            reduced = np.trace(reduced, axis1=q, axis2=reduced.ndim // 2 + q)
        # rebuild I/d (x) reduced in the original axis order
        mixed = reduced
        for q in sorted(qubits):
            half = mixed.ndim // 2
            mixed = np.expand_dims(mixed, q)
            mixed = np.expand_dims(mixed, half + 1 + q)
        identity = np.zeros([2 if (a % n) in qubits else 1 for a in range(2 * n)])
        for bits in np.ndindex(*([2] * len(qubits))):
            idx = [0] * (2 * n)
            for q, b in zip(sorted(qubits), bits):
                idx[q] = b
                idx[n + q] = b
            identity[tuple(idx)] = 1.0 / (2 ** len(qubits))
        return (1 - p) * rho + p * identity * mixed

    def _cx(self, rho, u, v):
        perm = np.arange(self.dim) ^ (self._bit[u] << (self.n - 1 - v))
        flat = rho.reshape(self.dim, self.dim)
        return flat[perm][:, perm].reshape([2] * (2 * self.n))

    def _rz(self, rho, v, theta):
        d = _rz(theta)[self._bit[v]]
        flat = rho.reshape(self.dim, self.dim) * np.outer(d, d.conj())
        return flat.reshape([2] * (2 * self.n))

    def density_matrix(self, gammas, betas):
        n = self.n
        rho = np.zeros((self.dim, self.dim), dtype=complex)
        rho[0, 0] = 1.0
        rho = rho.reshape([2] * (2 * n))
        for q in range(n):
            rho = self._depolarize(self._unitary1(rho, H, q), [q])
        for gamma, beta in zip(gammas, betas):
            for u, v, w in self.graph.edges:
                rho = self._depolarize(self._cx(rho, u, v), [u, v])
                rho = self._depolarize(self._rz(rho, v, -gamma * w), [v])
                rho = self._depolarize(self._cx(rho, u, v), [u, v])
            for q in range(n):
                rho = self._depolarize(self._unitary1(rho, _rx(2 * beta), q), [q])
        return rho.reshape(self.dim, self.dim)

    def expected_cut(self, gammas, betas) -> float:
        self.evaluations += 1
        rho = self.density_matrix(np.atleast_1d(gammas), np.atleast_1d(betas))
        probabilities = np.real(np.diag(rho))
        if not np.isclose(probabilities.sum(), 1.0, atol=1e-8):
            raise ValueError("trace is not 1")
        return float(probabilities @ self.cuts)
