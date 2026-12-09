"""Sparse k-dependent operators, leads and the transport system.

A lead is semi-infinite; its layers j = 0, 1, ... go away from the device:

    h = H[layer 0, layer 0],   t = H[layer 0, layer 1],   v = H[device, layer 0]
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


class KOperator:
    """O(k) = sum_n c_n(k) M_n with sparse (CSR) M_n.

    Bloch (R given):  c_n = exp(i k.R_n)        tight binding
    affine (R None):  c   = (1, k_1, k_2)       continuum model
    """

    def __init__(self, mats, R=None):
        self.mats = [sp.csr_matrix(m, dtype=complex) for m in mats]
        self.R = None if R is None else np.asarray(R, dtype=float)
        self.shape = self.mats[0].shape

    def __call__(self, k):
        """Dense O(k) as a NumPy array."""
        k = np.asarray(k, dtype=float)
        c = np.r_[1.0, k] if self.R is None else np.exp(1j * self.R @ k)
        return sum(ci * m for ci, m in zip(c, self.mats)).toarray()

    def grad(self, k):
        """[dO/dk_1, dO/dk_2] (dense): sum_n i R_n c_n M_n (Bloch) or [M_1, M_2] (affine)."""
        if self.R is None:
            return [self.mats[1].toarray(), self.mats[2].toarray()]
        c = np.exp(1j * self.R @ np.asarray(k, dtype=float))
        return [sum(1j * r * ci * m for r, ci, m in zip(self.R[:, a], c, self.mats)).toarray()
                for a in (0, 1)]

    def adjoint(self):
        return KOperator([m.conj().T for m in self.mats], None if self.R is None else -self.R)

    def nonzero(self, axis):
        """Rows (axis=0) or columns (axis=1) holding a nonzero for some k."""
        return np.unique(sum(abs(m) for m in self.mats).nonzero()[axis])

    def sub(self, rows, cols):
        return KOperator([m[rows][:, cols] for m in self.mats], self.R)

    @property
    def nnz(self):
        return sum(m.nnz for m in self.mats)


@dataclass
class Lead:
    """One lead. Contact sets (only these blocks enter the calculation):

    rows : rows of t, where t g t^dagger lands in the lead layer
    U    : columns of t and v; t g t^dagger and v g v^dagger need only g[U, U]
    C    : device atoms coupled to the lead, where Sigma = v g v^dagger lands
    """

    h: KOperator
    t: KOperator
    v: KOperator

    def __post_init__(self):
        self.rows = self.t.nonzero(0)
        self.U = np.union1d(self.t.nonzero(1), self.v.nonzero(1))
        self.C = self.v.nonzero(0)
        self.tU = self.t.sub(self.rows, self.U)
        self.vU = self.v.sub(self.C, self.U)


@dataclass
class TransportSystem:
    left: Lead
    right: Lead
    device: KOperator
    layers: np.ndarray            # device layer of each orbital (layer-resolved DOS)

    def sizes(self):
        """Matrix sizes that set memory and cost: n (layer), u (|U|), r (|rows|), c (|C|)."""
        out = {"n_device": self.device.shape[0]}
        for side, lead in (("L", self.left), ("R", self.right)):
            out.update({f"n_{side}": lead.h.shape[0], f"u_{side}": len(lead.U),
                        f"r_{side}": len(lead.rows), f"c_{side}": len(lead.C)})
        return out
