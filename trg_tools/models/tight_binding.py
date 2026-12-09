"""Atomistic tight-binding model of a twist stacking fault (geometry: trg_tools.lattice).

    model = TwistedRhombohedral(m=6, n_bottom=1, n_top=1, stacking="ABC-ABC")
    system = model.system()
    k, dist, ticks = model.kpath(("K", "G", "M", "K"), 60)

hopping   : options of lattice.bloch_hoppings (r_intra, rho_inter, v_pi, v_sigma, delta);
            default: nearest-neighbour intralayer hopping and vertical dimers
potential : on-site energy per device layer (eV); each lead takes its end value
"""

import numpy as np

from ..lattice import bloch_hoppings, build_stack, kpath
from ..system import Lead, TransportSystem


class TwistedRhombohedral:
    def __init__(self, m, n_bottom=1, n_top=1, stacking="ABC-ABC", twisted=True,
                 hopping=None, potential=None):
        self.geo = build_stack(m, n_bottom, n_top, stacking, twisted)
        self.cell, self.hopping = self.geo.cell, dict(hopping or {})
        self.potential = np.zeros(n_bottom + n_top) if potential is None else np.asarray(potential, float)
        self.params = dict(model="tight_binding", m=m, n_bottom=n_bottom, n_top=n_top,
                           stacking=stacking, twisted=twisted, hopping=self.hopping,
                           potential=self.potential.tolist(),
                           theta=self.cell.theta if twisted else 0.0)

    def system(self):
        g, L, hp, u = self.geo, self.cell.vectors, self.hopping, self.potential

        def lead(surface, deeper, u0):
            onsite = np.full(len(surface), u0) if u0 else None
            return Lead(bloch_hoppings(surface, surface, L, onsite=onsite, **hp),
                        bloch_hoppings(surface, deeper, L, **hp),
                        bloch_hoppings(g.xyz, surface, L, **hp))

        onsite = u[g.layer] if u.any() else None
        return TransportSystem(lead(*g.bottom, u[0]), lead(*g.top, u[-1]),
                               bloch_hoppings(g.xyz, g.xyz, L, onsite=onsite, **hp), g.layer)

    def points(self):
        b1, b2 = self.cell.reciprocal()
        return {"G": 0 * b1, "K": (2 * b1 + b2) / 3, "Kp": (b1 + 2 * b2) / 3, "M": b1 / 2}

    def kpath(self, labels=("K", "G", "M", "K"), n=60):
        return kpath([self.points()[l] for l in labels], n)

    @property
    def bz_area(self):
        return abs(np.linalg.det(self.cell.reciprocal()))

    def kmesh(self, n):
        f = (np.arange(n) + 0.5) / n - 0.5
        k = np.stack(np.meshgrid(f, f, indexing="ij"), -1).reshape(-1, 2) @ self.cell.reciprocal()
        return k, np.full(len(k), 1 / len(k))
