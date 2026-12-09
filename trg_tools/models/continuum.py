"""Continuum (k.p) model of a twist stacking fault, one valley (from SusceptibilityTools).

Basis per layer: plane waves q (|q_i| <= Qcut) x sublattice (A, B).

    intralayer   v_F (tau k_x sigma_x + k_y sigma_y) + U_l,  k = -tau K_l + (k + q) . b
    same angle   chi = +1 (AB, BC, CA): [[v4 k-, v3 k+], [gamma1, v4 k-]]
                 chi = -1 (BA, CB, AC): [[v4 k+, gamma1], [v3 k-, v4 k+]],  k-(+) = -(tau k_x -(+) i k_y)
    twist        Bistritzer-MacDonald T_1,2,3 with (u_AA, u_AB), q -> q + (0,0), (-tau,0), (-tau,-tau)

k = (k_1, k_2) is fractional (moire) for twisted stacks and Cartesian (1/A, from the
valley) for untwisted ones. H is affine in k, so H(k) = H0 + k1 H1 + k2 H2 exactly.
Layer list: 2 bottom-lead layers, the device, 2 top-lead layers.
"""

import numpy as np

from ..lattice import A, kpath
from ..system import KOperator, Lead, TransportSystem

SX, SY, S0 = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.eye(2)
CHIRALITY = {"AB": 1, "BC": 1, "CA": 1, "BA": -1, "CB": -1, "AC": -1}


def tunneling_fit(theta):
    """(u_AA, u_AB) in eV of relaxed twisted bilayers (PRResearch 1, 013001), 0.42-5 deg."""
    t = abs(theta)
    return (0.07881664 / (1 + (0.46655647 / t) ** 1.81002046),
            0.08455992 + 0.02428948 / (1 + (t / 1.04079245) ** 2.86625337))


class ContinuumRhombohedral:
    def __init__(self, theta, n_bottom=1, n_top=1, stacking="ABC-ABC", valley=1, Qcut=3,
                 twisted=True, potential=None, vf=2.6 * np.sqrt(3) / 2 * A, gamma1=0.339,
                 gamma3=0.28, gamma4=-0.140, u_AA=None, u_AB=None):
        self.tau, self.twisted, self.n_dev = valley, twisted, n_bottom + n_top
        self.vf, self.gamma1 = vf, gamma1
        self.v3, self.v4 = gamma3 * np.sqrt(3) / 2 * A, gamma4 * np.sqrt(3) / 2 * A
        fit = tunneling_fit(theta) if twisted else (0.0, 0.0)
        self.u_AA, self.u_AB = u_AA if u_AA is not None else fit[0], u_AB if u_AB is not None else fit[1]
        Q = Qcut if twisted else 0
        self.q = np.mgrid[-Q:Q + 1, -Q:Q + 1].reshape(2, -1).T
        self.d = 2 * len(self.q)
        kD = 2 * 4 * np.pi / (3 * A) * np.sin(np.radians(theta) / 2) if twisted else 0.0
        self.b = np.sqrt(3) * kD * np.array([[-0.5, -np.sqrt(3) / 2], [1.0, 0.0]])
        self.K = kD * np.array([[np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, 0.5]])
        nb, nt = n_bottom + 2, n_top + 2
        self.angle = [0] * nb + [int(twisted)] * nt
        top = [(nb + j) % 3 for j in range(nt)] if stacking == "ABC-ABC" else \
              [(nb - 1 - j) % 3 for j in range(nt)]                  # "ABC-CBA": mirrored
        self.sequence = ["ABC"[i % 3] for i in range(nb)] + ["ABC"[i] for i in top]
        u = np.zeros(self.n_dev) if potential is None else np.asarray(potential, float)
        self.potential = np.r_[u[0], u[0], u, u[-1], u[-1]]
        self.params = dict(model="continuum", theta=theta, n_bottom=n_bottom, n_top=n_top,
                           stacking=stacking, valley=valley, Qcut=Q, twisted=twisted,
                           u_AA=self.u_AA, u_AB=self.u_AB, potential=u.tolist())

    def _k(self, layer, km, q):
        if not self.twisted:
            return np.asarray(km, float)
        return -self.tau * self.K[self.angle[layer]] + (np.asarray(km) + q) @ self.b

    def stack_hamiltonian(self, km):
        """Dense H of the whole layer list at k = km."""
        tau, d, n = self.tau, self.d, len(self.angle)
        H = np.zeros((n * d, n * d), complex)
        at = lambda l, iq: slice(l * d + 2 * iq, l * d + 2 * iq + 2)
        qindex = {tuple(q): i for i, q in enumerate(self.q)}
        w = np.exp(1j * tau * 2 * np.pi / 3)
        uA, uB = self.u_AA, self.u_AB
        T_bm = {(0, 0): np.array([[uA, uB], [uB, uA]]),
                (-tau, 0): np.array([[uA, uB / w], [uB * w, uA]]),
                (-tau, -tau): np.array([[uA, uB * w], [uB / w, uA]])}

        def put(i, j, T):
            H[i, j], H[j, i] = T, T.conj().T

        for l in range(n):
            for iq, q in enumerate(self.q):
                k = self._k(l, km, q)
                H[at(l, iq), at(l, iq)] = self.vf * (tau * k[0] * SX + k[1] * SY) + self.potential[l] * S0
            if l == n - 1:
                continue
            if self.angle[l] == self.angle[l + 1]:
                chi = CHIRALITY.get(self.sequence[l] + self.sequence[l + 1], 0)
                for iq, q in enumerate(self.q):
                    k = self._k(l, km, q)
                    km_, kp_ = -(tau * k[0] - 1j * k[1]), -(tau * k[0] + 1j * k[1])
                    T = {1: [[self.v4 * km_, self.v3 * kp_], [self.gamma1, self.v4 * km_]],
                         -1: [[self.v4 * kp_, self.gamma1], [self.v3 * km_, self.v4 * kp_]]}.get(chi)
                    put(at(l, iq), at(l + 1, iq), np.array(T) if T else self.gamma1 * S0)
            else:
                for iq, q in enumerate(self.q):
                    for dq, T in T_bm.items():
                        jq = qindex.get((q[0] + dq[0], q[1] + dq[1]))
                        if jq is not None:
                            put(at(l, iq), at(l + 1, jq), T)
        return H

    def system(self):
        H0 = self.stack_hamiltonian((0, 0))
        H1, H2 = self.stack_hamiltonian((1, 0)) - H0, self.stack_hamiltonian((0, 1)) - H0
        tol = 1e-12 * max(abs(H0).max(), abs(H1).max(), abs(H2).max(), 1)
        d, nd = self.d, self.n_dev

        def block(r, c):          # layers r[0]:r[1] x c[0]:c[1]
            r, c = slice(r[0] * d, r[1] * d), slice(c[0] * d, c[1] * d)
            return KOperator([np.where(abs(X[r, c]) > tol, X[r, c], 0) for X in (H0, H1, H2)])

        dev, bs, bn, ts, tn = (2, 2 + nd), (1, 2), (0, 1), (2 + nd, 3 + nd), (3 + nd, 4 + nd)
        left = Lead(block(bs, bs), block(bs, bn), block(dev, bs))      # surface, next layer
        right = Lead(block(ts, ts), block(ts, tn), block(dev, ts))
        return TransportSystem(left, right, block(dev, dev), np.repeat(np.arange(nd), d))

    def points(self):
        """Fractional G, K (bottom Dirac point), Kp (top), M."""
        K, Kp = np.linalg.solve(self.b.T, self.tau * self.K.T).T
        return {"G": 0 * K, "K": K, "Kp": Kp, "M": (K + Kp) / 2}

    def kpath(self, labels=("K", "G", "M", "Kp"), n=60):
        """Path with Cartesian distance; k returned in fractional coordinates."""
        k, dist, ticks = kpath([self.points()[l] @ self.b for l in labels], n)
        return np.linalg.solve(self.b.T, k.T).T, dist, ticks

    bz_area = 1.0                                       # k is fractional

    def kmesh(self, n):
        f = (2 * np.arange(n) - (n - 1)) / (2 * n)
        k = np.stack(np.meshgrid(f, f, indexing="ij"), -1).reshape(-1, 2)
        return k, np.full(len(k), 1 / len(k))

    def kline(self, kmax=0.05, n=101):
        """Cartesian line through the valley (untwisted stacks)."""
        s = np.linspace(-kmax, kmax, n)
        return np.c_[s, 0 * s], s, np.array([-kmax, 0, kmax])
