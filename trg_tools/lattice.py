"""Geometry of a twist stacking fault in rhombohedral graphite, and its hoppings.

Graphene: a1 = a (1, 0), a2 = a (1/2, sqrt(3)/2), sites A = 0 and B = delta = (a1 + a2) / 3.
Commensurate (m, 1) cell: t1 = m a1 + (m+1) a2 (bottom) and (m+1) a1 + m a2 (top)
have equal length; each block is rotated so that its t1 lies along x, giving

    L1 = |t1| (1, 0),  L2 = |t1| (1/2, sqrt(3)/2),  cos(theta) = (3m^2+3m+1/2) / (3m^2+3m+1)

with N = 3m^2 + 3m + 1 sites per sublattice and layer. In an ABC block, layer
l + 1 is layer l shifted by delta, so B of layer l lies exactly below A of l + 1.
Device layers: bottom block l = 0..n_bottom-1 (shift l delta), then the top block
with shift s0 + j sign delta:  "ABC-ABC": s0 = n_bottom, sign = +1 (continues the
sequence, theta -> 0 is a perfect crystal);  "ABC-CBA": s0 = n_bottom - 1, sign = -1.
Leads continue each block, one layer per step c = (delta, a_z).
"""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .system import KOperator

A = 2.46                          # graphene lattice constant (A)
A_CC = A / np.sqrt(3)             # carbon-carbon distance (A)
A_Z = 3.35                        # interlayer distance (A)
A1, A2 = A * np.array([1.0, 0.0]), A * np.array([0.5, np.sqrt(3) / 2])
DELTA = (A1 + A2) / 3


def twist_angle(m):
    n = 3 * m * m + 3 * m + 1
    return np.degrees(np.arccos((n - 0.5) / n))


def rotation(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def cell_sites(t1, t2):
    """Integer points n with 0 <= f < 1, f = M^{-1} n: exact as 0 <= adj(M) n < det M."""
    M = np.array([t1, t2]).T
    N = round(np.linalg.det(M))
    adj = np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]])
    corners = np.array([[0, 0], t1, t2, np.add(t1, t2)])
    lo, hi = corners.min(0), corners.max(0)
    n = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1].reshape(2, -1)
    f = adj @ n
    inside = np.all((f >= 0) & (f < N), axis=0)
    assert inside.sum() == N
    return n[:, inside].T


class MoireCell:
    def __init__(self, m):
        self.m, self.phi, self.sites = m, {}, {}
        for block, t1 in (("bottom", (m, m + 1)), ("top", (m + 1, m))):
            v = t1[0] * A1 + t1[1] * A2
            self.phi[block] = -np.arctan2(v[1], v[0])
            self.sites[block] = cell_sites(t1, (-t1[1], t1[0] + t1[1]))   # t2 = t1 rotated 60 deg
        self.vectors = np.linalg.norm(v) * np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
        self.theta = np.degrees(self.phi["top"] - self.phi["bottom"])

    def reciprocal(self):
        """Rows b1, b2 with L_i . b_j = 2 pi delta_ij."""
        return 2 * np.pi * np.linalg.inv(self.vectors).T

    def layer(self, block, shift):
        """In-plane positions of one layer (all A sites, then all B sites)."""
        a = self.sites[block] @ np.array([A1, A2])
        return (np.vstack([a, a + DELTA]) + shift * DELTA) @ rotation(self.phi[block]).T

    def delta(self, block):
        return rotation(self.phi[block]) @ DELTA

    def wrap(self, xyz):
        f = xyz[:, :2] @ np.linalg.inv(self.vectors)
        return np.c_[(f - np.floor(f + 1e-12)) @ self.vectors, xyz[:, 2]]


def build_stack(m, n_bottom=1, n_top=1, stacking="ABC-ABC", twisted=True):
    """Return device positions, layer labels and the two lead layers next to each end."""
    cell = MoireCell(m)
    top = "top" if twisted else "bottom"        # twisted=False: perfect crystal reference
    sign, s0 = {"ABC-ABC": (1, n_bottom), "ABC-CBA": (-1, n_bottom - 1)}[stacking]
    xy = [cell.layer("bottom", l) for l in range(n_bottom)]
    xy += [cell.layer(top, s0 + sign * j) for j in range(n_top)]
    xyz = [np.c_[p, np.full(len(p), i * A_Z)] for i, p in enumerate(xy)]
    cb, ct = np.r_[cell.delta("bottom"), A_Z], np.r_[sign * cell.delta(top), A_Z]
    bottom, top_ = cell.wrap(xyz[0] - cb), cell.wrap(xyz[-1] + ct)
    # The second lead layer is the first one translated (not wrapped): same gauge.
    return SimpleNamespace(cell=cell, xyz=np.vstack([cell.wrap(p) for p in xyz]),
                           layer=np.repeat(np.arange(len(xyz)), [len(p) for p in xyz]),
                           bottom=(bottom, bottom - cb), top=(top_, top_ + ct))


def hopping(d, v_pi=-2.7, v_sigma=0.48, delta=0.184 * A):
    """Slater-Koster p_z hopping t(d) (eV) with exponential decay."""
    r = np.linalg.norm(d, axis=1)
    c2 = (d[:, 2] / r) ** 2
    return v_pi * np.exp(-(r - A_CC) / delta) * (1 - c2) + v_sigma * np.exp(-(r - A_Z) / delta) * c2


def bloch_hoppings(xi, xj, L, r_intra=1.3 * A_CC, rho_inter=0.5 * A_CC, onsite=None, **sk):
    """KOperator O_ij(k) = sum_R t(x_j + R - x_i) exp(i k.R).

    Bonds kept: same layer with length <= r_intra (default: nearest neighbours), adjacent
    layers with in-plane length <= rho_inter (default: vertical dimers only). Larger
    values give the full Slater-Koster model (e.g. both 4 a_cc).
    """
    cut = max(r_intra, np.hypot(A_Z, rho_inter)) + 1e-4
    span = np.linalg.norm(np.ptp(np.r_[xi[:, :2], xj[:, :2]], axis=0))
    n = int(np.ceil((cut + span) / (np.sqrt(3) / 2 * np.linalg.norm(L[0])))) + 1
    tree, mats, Rs = cKDTree(xi), [], []
    for R in np.mgrid[-n:n + 1, -n:n + 1].reshape(2, -1).T @ L:
        R3 = np.r_[R, 0.0]
        pairs = tree.sparse_distance_matrix(cKDTree(xj + R3), cut, output_type="coo_matrix")
        i, j = pairs.row, pairs.col
        d = xj[j] + R3 - xi[i]
        same, rho = abs(d[:, 2]) < A_Z / 2, np.hypot(d[:, 0], d[:, 1])   # 1e-4: whole shells
        keep = np.where(same, (rho > 1e-8) & (rho <= r_intra + 1e-4),
                        (abs(d[:, 2]) < 1.5 * A_Z) & (rho <= rho_inter + 1e-4))
        if keep.any():
            mats.append(sp.coo_matrix((hopping(d[keep], **sk), (i[keep], j[keep])),
                                      shape=(len(xi), len(xj))))
            Rs.append(R)
    if onsite is not None:
        mats.append(sp.diags(onsite))
        Rs.append(np.zeros(2))
    if not mats:
        mats, Rs = [sp.coo_matrix((len(xi), len(xj)))], [np.zeros(2)]
    return KOperator(mats, Rs)


def kpath(corners, n):
    """n points on straight segments through ``corners``: (k, distance, tick positions)."""
    corners = np.asarray(corners, dtype=float)
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    ticks = np.r_[0, np.cumsum(lengths)]
    dist = np.linspace(0, ticks[-1], n)
    seg = np.clip(np.searchsorted(ticks, dist, side="right") - 1, 0, len(lengths) - 1)
    frac = (dist - ticks[seg]) / lengths[seg]
    return corners[seg] + frac[:, None] * (corners[seg + 1] - corners[seg]), dist, ticks
