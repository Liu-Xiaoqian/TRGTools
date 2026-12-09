"""Surface Green's function, self-energies and transmission for a batch of energies.

    lead     g = (z - h - t g t^dagger)^{-1}           (mixing iteration, as in TRGTools)
    device   G = (z - H_D - Sigma_L - Sigma_R)^{-1},    Sigma = v g v^dagger
             T = Tr[Gamma_R G_RL Gamma_L G_RL^dagger],  Gamma = i (Sigma - Sigma^dagger)
             DOS = -Im Tr G / pi

No inverse is formed: only the needed columns of G are solved for (U columns in
the lead, C_L columns in the device, all columns only for the DOS).
"""

import numpy as np


def shifted(xp, z, H):
    """Return the batch z_b - H, shape (B, n, n), with z added on the diagonal in place."""
    A = xp.empty((len(z),) + H.shape, H.dtype)
    A[...] = -H
    A.reshape(len(z), -1)[:, :: H.shape[0] + 1] += z[:, None]
    return A


def solve_columns(xp, A, cols):
    """Return A^{-1}[:, cols] for a batch A (B, n, n) by solving A X = (unit columns)."""
    E = xp.zeros(A.shape[:2] + (len(cols),), A.dtype)
    E[:, cols, xp.arange(len(cols))] = 1
    return xp.linalg.solve(A, E)


def surface_green(b, zh, t, U, rows, alpha=0.5, tol=1e-5, rtol=1e-5, max_iter=500):
    """Return (g[U, U] (B, u, u), iterations, unconverged indices).

    zh = z - h (B, n, n), t = t[rows, U] (r, u). Iteration (SurGreen of TRGTools):
        G0 = (z - h)^{-1},  Gi = 0
        until allclose(G0, Gi):  Gi = alpha G0 + (1 - alpha) Gi,  G0 = (z - h - t Gi t^dagger)^{-1}
    """
    xp = b.xp
    G0 = solve_columns(xp, zh, U)[:, U]
    Gi = xp.zeros_like(G0)
    iterations = np.zeros(len(zh), dtype=int)
    todo = np.arange(len(zh))
    for _ in range(max_iter):
        close = xp.abs(G0[todo] - Gi[todo]) <= tol + rtol * xp.abs(Gi[todo])
        todo = todo[~b.asnumpy(close.all(axis=(1, 2)))]
        if todo.size == 0:
            break
        Gi[todo] = alpha * G0[todo] + (1 - alpha) * Gi[todo]
        A = zh[todo]
        A[:, rows[:, None], rows] -= t @ Gi[todo] @ t.conj().T
        G0[todo] = solve_columns(xp, A, U)[:, U]
        iterations[todo] += 1
    return G0, iterations, todo


def device_green(b, zH, sigmas, dos=False, layers=None):
    """Return {"T"} (and "dos", "layer_dos") for zH = z - H_D (B, n_D, n_D), overwritten.

    sigmas = [(Sigma_L, C_L), (Sigma_R, C_R)] with Sigma (B, c, c) on contact atoms C.
    """
    xp = b.xp
    (sL, CL), (sR, CR) = sigmas
    for s, C in sigmas:
        zH[:, C[:, None], C] -= s
    G = solve_columns(xp, zH, xp.arange(zH.shape[1]) if dos else CL)
    G_RL = G[:, CR][:, :, CL] if dos else G[:, CR]
    gamma = lambda s: 1j * (s - s.conj().transpose(0, 2, 1))
    A = G_RL @ gamma(sL) @ G_RL.conj().transpose(0, 2, 1)
    out = {"T": b.asnumpy(xp.einsum("bij,bji->b", gamma(sR), A).real)}
    if dos:
        local = b.asnumpy(-xp.diagonal(G, axis1=1, axis2=2).imag / np.pi)
        out["dos"] = local.sum(axis=1)
        out["layer_dos"] = np.stack([np.bincount(layers, weights=w) for w in local])
    return out
