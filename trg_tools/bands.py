"""Band structures and plots (any TransportSystem: tight binding or k.p).

bulk bands of a lead:  H(k, kz) = h(k) + t(k) e^{i kz} + t(k)^dagger e^{-i kz}
slab:                  [n lead layers] - device - [n lead layers], periodic in-plane

T(E, k) is nonzero only where both leads have bulk states.
"""

import numpy as np
import scipy.sparse as sp

from .system import KOperator


def bulk_bands(lead, kpoints, nkz=24):
    """E (nk, nkz, n): bulk bands of a lead at each k and kz."""
    kz = 2 * np.pi * np.arange(nkz) / nkz
    out = []
    for k in kpoints:
        h, t = lead.h(k), lead.t(k)
        out.append([np.linalg.eigvalsh(h + t * np.exp(1j * q) + t.conj().T * np.exp(-1j * q))
                    for q in kz])
    return np.array(out)


def slab(system, n_lead=4):
    """KOperator of the device with n_lead layers of each lead (finite in z, periodic in-plane)."""
    pieces, size = [(system.device, 0, 0)], [system.device.shape[0]]    # (operator, block i, block j)
    for lead in (system.left, system.right):
        for j in range(n_lead):
            b, link = len(size), (lead.v if j == 0 else lead.t)
            pieces += [(lead.h, b, b), (link, 0 if j == 0 else b - 1, b),
                       (link.adjoint(), b, 0 if j == 0 else b - 1)]
            size.append(lead.h.shape[0])
    start, N = np.cumsum([0] + size), sum(size)
    place = lambda m, i, j: sp.csr_matrix((m.tocoo().data, (m.tocoo().row + start[i],
                                           m.tocoo().col + start[j])), shape=(N, N))
    if system.device.R is None:                         # affine: add term by term
        return KOperator([sum(place(op.mats[q], i, j) for op, i, j in pieces) for q in range(3)])
    return KOperator([place(m, i, j) for op, i, j in pieces for m in op.mats],
                     np.vstack([op.R for op, i, j in pieces]))


def slab_bands(system, kpoints, n_lead=4):
    """E (nk, n_states) of the slab along kpoints."""
    H = slab(system, n_lead)
    return np.array([np.linalg.eigvalsh(H(k)) for k in kpoints])


# ----------------------------------------------------------------------- plots
def _kaxis(ax, dist, ticks, labels):
    ax.set_xlim(dist[0], dist[-1])
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_xticklabels([{"G": r"$\Gamma$", "Kp": "K'"}.get(l, l) for l in labels]
                           if labels is not None else [""] * len(ticks))
        for x in ticks:
            ax.axvline(x, color="0.8", lw=0.6)


def plot_bands(ax, dist, E, ticks=None, labels=None, ylim=None, color="k", lw=0.7):
    ax.plot(dist, E, color=color, lw=lw)
    _kaxis(ax, dist, ticks, labels)
    ax.set_ylabel("E (eV)")
    if ylim is not None:
        ax.set_ylim(ylim)


def plot_bulk(ax, dist, E, color="0.6", alpha=0.4, label=None):
    """Shade projected bulk bands E (nk, nkz, n): band j covers [min, max] over kz."""
    lo, hi = E.min(axis=1), E.max(axis=1)
    for j in range(E.shape[2]):
        ax.fill_between(dist, lo[:, j], hi[:, j], color=color, alpha=alpha, lw=0,
                        label=label if j == 0 else None)


def plot_transmission(ax, dist, energies, T, ticks=None, labels=None, log=True):
    from matplotlib.colors import LogNorm

    norm = LogNorm(vmin=max(np.nanmax(T) * 1e-8, 1e-12), vmax=np.nanmax(T)) if log else None
    m = ax.pcolormesh(dist, energies, np.clip(T, 1e-30, None).T, norm=norm, cmap="magma",
                      shading="nearest")
    ax.figure.colorbar(m, ax=ax, label="T")
    _kaxis(ax, dist, ticks, labels)
    ax.set_ylabel("E (eV)")
