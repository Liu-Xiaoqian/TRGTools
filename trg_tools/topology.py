"""Topology of the states below the Fermi energy ef (gapped along the loop or mesh).

Berry phase   Wilson loop along a closed k loop
Zak phase     Wilson loop along kz of a lead's bulk, H(k, kz) = h + t e^{i kz} + h.c.
Chern number  Kubo Berry curvature with the exact dH/dk, integrated over a k-mesh

H is any KOperator, e.g. lead.h or trg_tools.bands.slab(system).
"""

import numpy as np


def wilson_phase(hamiltonians, ef=0.0):
    """Berry phase (-pi, pi] of the states below ef along a closed loop of Hamiltonians.

    gamma = -Im ln prod_j det <u_j | u_{j+1}>,  u_N = u_0;  needs a gap at ef on the loop.
    """
    states = []
    for H in hamiltonians:
        E, U = np.linalg.eigh(H)
        states.append(U[:, E < ef])
    if len({u.shape[1] for u in states}) > 1:
        raise ValueError("The number of states below ef changes along the loop (no gap).")
    M = np.eye(states[0].shape[1])
    for a, b in zip(states, states[1:] + states[:1]):
        M = M @ (a.conj().T @ b)
    gamma = -np.angle(np.linalg.det(M))        # defined mod 2 pi; np.angle gives (-pi, pi]
    return gamma + 2 * np.pi if gamma < -np.pi + 1e-9 else gamma   # pi, not -pi (round-off)


def berry_phase(H, kloop, ef=0.0):
    """Berry phase of the states below ef along the closed loop kloop (last point != first)."""
    return wilson_phase([H(k) for k in kloop], ef)


def zak_phase(lead, kpoints, nkz=64, ef=0.0):
    """Zak phase (units of pi) along kz of a lead's bulk, at each in-plane k.

    Rhombohedral graphite: 1 inside the nodal ring (|f(k)| < gamma_1), where the surface
    flat bands are, 0 outside.
    """
    kz = 2 * np.pi * np.arange(nkz) / nkz
    out = []
    for k in kpoints:
        h, t = lead.h(k), lead.t(k)
        out.append(wilson_phase([h + t * np.exp(1j * q) + t.conj().T * np.exp(-1j * q)
                                 for q in kz], ef) / np.pi)
    return np.array(out)


def berry_curvature(H, k, ef=0.0):
    """Berry curvature of all states below ef at k (Kubo formula, exact dH/dk):

    Omega = -2 Im sum_{n occ, m empty} <n|dH/dk1|m><m|dH/dk2|n> / (E_n - E_m)^2
    """
    E, U = np.linalg.eigh(H(k))
    occ = E < ef
    v1, v2 = (U.conj().T @ d @ U for d in H.grad(k))
    dE = E[occ, None] - E[None, ~occ]
    return -2 * np.imag(np.sum(v1[np.ix_(occ, ~occ)] * v2[np.ix_(~occ, occ)].T / dE**2))


def chern_number(H, kpoints, weights, area, ef=0.0):
    """C = (1/2 pi) int_BZ Omega d^2k on a mesh (weights sum to 1, area of the BZ in k units)."""
    return area / (2 * np.pi) * sum(w * berry_curvature(H, k, ef) for k, w in zip(kpoints, weights))
