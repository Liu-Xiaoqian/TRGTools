"""Geometry, Hamiltonians and Green's functions against exact references."""

import numpy as np
import pytest
import scipy.sparse as sp

from trg_tools import (ContinuumRhombohedral, KOperator, Lead, Settings, TransportRunner,
                       TransportSystem, TwistedRhombohedral)
from trg_tools.backend import NGPU, Backend
from trg_tools.greens import device_green, shifted, surface_green
from trg_tools.lattice import A_CC, build_stack, twist_angle

gpu = pytest.mark.skipif(not NGPU, reason="needs a GPU")
K0 = np.array([0.13, -0.27])
FULL = {"r_intra": 4 * A_CC, "rho_inter": 4 * A_CC}   # long-range Slater-Koster


def chain(n=4, t=-1.0):
    """1D chain: g = (z - sqrt(z - 2) sqrt(z + 2)) / 2 and T = 1 for |E| < 2."""
    one, H = sp.csr_matrix([[t]]), t * (np.eye(n, k=1) + np.eye(n, k=-1))
    vL, vR = np.zeros((n, 1)), np.zeros((n, 1))
    vL[0], vR[-1] = t, t
    lead = lambda v: Lead(KOperator([0 * one]), KOperator([one]), KOperator([v]))
    return TransportSystem(lead(vL), lead(vR), KOperator([H]), np.arange(n))


def full_surface_green(lead, z, alpha=0.5, tol=1e-10):
    """The original SurGreen iteration with full n x n inverses."""
    h, t = lead.h(K0), lead.t(K0)
    G0, Gi = np.linalg.inv(z - h), 0 * h
    while not np.allclose(G0, Gi, atol=tol, rtol=0):
        Gi = alpha * G0 + (1 - alpha) * Gi
        G0 = np.linalg.inv(z * np.eye(len(h)) - h - t @ Gi @ t.conj().T)
    return G0


def lead_green(b, lead, z, **kw):
    return surface_green(b, shifted(np, z, lead.h(K0)), lead.tU(K0), lead.U, lead.rows, **kw)


@pytest.mark.parametrize("m", [1, 2, 5])
def test_cell(m):
    g = build_stack(m, 2, 2)
    n = 2 * (3 * m * m + 3 * m + 1)
    assert len(g.xyz) == 4 * n and abs(g.cell.theta - twist_angle(m)) < 1e-10
    for l in (0, 2):              # each rhombohedral pair has n/2 vertical dimers
        d = g.xyz[g.layer == l, None, :2] - g.xyz[None, g.layer == l + 1, :2]
        f = d @ np.linalg.inv(g.cell.vectors)
        assert (np.linalg.norm((f - np.round(f)) @ g.cell.vectors, axis=-1) < 1e-9).sum() == n // 2


@pytest.mark.parametrize("twisted", [True, False])
def test_hermitian(twisted):
    s = TwistedRhombohedral(2, 1, 2, twisted=twisted, hopping=FULL).system()
    for H in (s.device(K0), s.left.h(K0), s.right.h(K0)):
        assert abs(H - H.conj().T).max() < 1e-12


def test_dimer_only_halves_contact():
    assert TwistedRhombohedral(1).system().sizes()["u_L"] == 14 // 2
    assert TwistedRhombohedral(1, hopping=FULL).system().sizes()["u_L"] == 14


def test_continuum_affine_exact():
    m = ContinuumRhombohedral(1.2, Qcut=1)
    s, d = m.system(), m.d
    assert abs(s.device(K0) - m.stack_hamiltonian(K0)[2 * d:4 * d, 2 * d:4 * d]).max() < 1e-12


def test_continuum_equals_susceptibility_tools():
    models = pytest.importorskip("chi_tools.models")
    ref = models.RhombohedralMultilayer(V=0, nlayer=4, theta=1.2, Qcut=2, reverse=True, twist=True)
    mine = ContinuumRhombohedral(1.2, Qcut=2)
    mine.angle, mine.sequence, mine.potential = list(ref.ang), list(ref.seq), np.zeros(4)
    for tau in (1, -1):
        mine.tau = tau
        assert abs(mine.stack_hamiltonian(K0) - ref.hamiltonian(K0, tau)).max() < 1e-12


def test_chain_analytic():
    z = np.array([-1.5, 0.8, 2.5]) + 0.05j
    g, _, bad = lead_green(Backend("cpu"), chain().left, z, tol=1e-12, rtol=0, max_iter=10**5)
    assert bad.size == 0
    assert np.allclose(g[:, 0, 0], (z - np.sqrt(z - 2) * np.sqrt(z + 2)) / 2, atol=1e-9)
    T = TransportRunner(chain(), [K0], [-1.2, 0.7, 2.4], Settings(eta=1e-4, tol=1e-9, max_iter=10**6),
                        device="cpu", log=None).run()["T"][0]
    assert np.allclose(T, [1, 1, 0], atol=1e-2)


@pytest.mark.parametrize("hopping", [{}, FULL])
def test_contact_block_equals_full_iteration(hopping):
    lead = TwistedRhombohedral(1, hopping=hopping).system().left
    z = np.array([0.3, -0.6]) + 0.02j
    g, _, _ = lead_green(Backend("cpu"), lead, z, tol=1e-10, rtol=0, max_iter=10**5)
    for b in range(2):
        assert abs(g[b] - full_surface_green(lead, z[b])[np.ix_(lead.U, lead.U)]).max() < 1e-7


@pytest.mark.parametrize("dos", [False, True])
def test_transmission_equals_full_inverse(dos):
    s = TwistedRhombohedral(1, 1, 2, hopping=FULL).system()
    z = np.array([0.25, -0.4]) + 0.02j
    b, sig, ref = Backend("cpu"), [], []
    for lead in (s.left, s.right):
        g, _, _ = lead_green(b, lead, z, tol=1e-10, rtol=0, max_iter=10**5)
        sig.append((lead.vU(K0) @ g @ lead.vU(K0).conj().T, lead.C))
        v = lead.v(K0)
        ref.append([v @ full_surface_green(lead, zb) @ v.conj().T for zb in z])
    out = device_green(b, shifted(np, z, s.device(K0)), sig, dos, s.layers)
    for i, zb in enumerate(z):
        G = np.linalg.inv(zb * np.eye(len(s.layers)) - s.device(K0) - ref[0][i] - ref[1][i])
        gL, gR = (1j * (x[i] - x[i].conj().T) for x in ref)
        assert abs(out["T"][i] - np.trace(gL @ G @ gR @ G.conj().T).real) < 1e-7
        if dos:
            assert abs(out["dos"][i] + np.trace(G).imag / np.pi) < 1e-7
            assert abs(out["layer_dos"][i].sum() - out["dos"][i]) < 1e-9


def test_crystal_has_integer_transmission():
    m = TwistedRhombohedral(1, twisted=False)
    r = TransportRunner(m.system(), [m.points()["K"] + [0.08, 0.02]], np.linspace(-0.6, 0.6, 9),
                        Settings(eta=1e-5, tol=1e-9, max_iter=50000), device="cpu", log=None).run()
    assert abs(r["T"] - np.round(r["T"])).max() < 0.01 and r["T"].max() > 0.99


def test_continuum_crystal_gap():
    """gamma0, gamma1 only: bulk band |gamma1 - v k| <= E <= gamma1 + v k."""
    m = ContinuumRhombohedral(1.0, 2, 2, twisted=False, gamma3=0, gamma4=0)
    lo, hi = abs(m.gamma1 - m.vf * 0.05), m.gamma1 + m.vf * 0.05
    T = TransportRunner(m.system(), [[0.05, 0]], [lo / 2, (lo + hi) / 2, 1.2 * hi],
                        Settings(eta=1e-5, tol=1e-9, max_iter=50000), device="cpu", log=None).run()["T"]
    assert np.allclose(T, [[0, 1, 0]], atol=1e-2)


@pytest.mark.parametrize("config", [("cpu", "complex64"), pytest.param(("gpu", "complex128"), marks=gpu)])
def test_precision_and_gpu(config):
    s, E = TwistedRhombohedral(1, 1, 2).system(), np.linspace(-0.4, 0.4, 5)
    T = [TransportRunner(s, [K0], E, Settings(eta=1e-2), device=d, precision=p, log=None).run()["T"]
         for d, p in (("cpu", "complex128"), config)]
    assert abs(T[1] - T[0]).max() < (1e-3 if config[1] == "complex64" else 1e-10)


# -------------------------------------------------------------------- topology
def test_slab_operator():
    from trg_tools.bands import slab
    for model in (TwistedRhombohedral(1), ContinuumRhombohedral(1.2, Qcut=1)):
        H, e = slab(model.system(), 2), 1e-6
        assert abs(H(K0) - H(K0).conj().T).max() < 1e-12
        for g, d in zip(H.grad(K0), np.eye(2)):          # exact dH/dk vs finite difference
            assert abs(g - (H(K0 + e * d) - H(K0 - e * d)) / (2 * e)).max() < 1e-8


def test_chern_qwz():
    """Qi-Wu-Zhang model: C = -sign(m) for 0 < |m| < 2, 0 for |m| > 2."""
    from trg_tools.topology import chern_number
    sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1])
    f = (np.arange(20) + 0.5) / 20
    k = 2 * np.pi * np.stack(np.meshgrid(f, f), -1).reshape(-1, 2)
    for m, C in ((1.0, -1), (-1.0, 1), (3.0, 0)):
        H = KOperator([m * sz, (sz - 1j * sx) / 2, (sz + 1j * sx) / 2, (sz - 1j * sy) / 2,
                       (sz + 1j * sy) / 2], [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        assert abs(chern_number(H, k, np.full(len(k), 1 / len(k)), (2 * np.pi) ** 2) - C) < 1e-3


def test_zak_and_berry_phase():
    """Zak phase pi inside the nodal ring |f(k)| < gamma_1, 0 outside; Dirac point: pi."""
    from trg_tools.topology import berry_phase, zak_phase
    model = TwistedRhombohedral(1, twisted=False)
    lead, K = model.system().left, model.points()["K"]
    for nkz in (32, 40, 64):                        # compare mod 2 pi
        zak = zak_phase(lead, [K + [0.02, 0], K + [0.2, 0]], nkz=nkz)
        assert np.allclose(np.exp(1j * np.pi * zak), [-1, 1], atol=1e-8)
        assert np.allclose(zak, [1, 0], atol=1e-8)  # branch (-pi, pi]: pi, never -pi
    t = 2 * np.pi * np.arange(40) / 40
    loop = K + 0.02 * np.c_[np.cos(t), np.sin(t)]
    assert abs(abs(berry_phase(lead.h, loop)) - np.pi) < 1e-8


def test_valley_chern():
    from trg_tools.bands import slab
    from trg_tools.topology import chern_number
    C = []
    for tau in (1, -1):
        m = ContinuumRhombohedral(1.2, 2, 2, Qcut=2, valley=tau, potential=[-0.03, -0.01, 0.01, 0.03])
        k, w = m.kmesh(10)
        C.append(chern_number(slab(m.system(), 0), k, w, m.bz_area, ef=0.0))
    assert np.allclose(C, [-2, 2], atol=0.02)
