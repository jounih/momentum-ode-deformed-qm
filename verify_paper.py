#!/usr/bin/env python3
"""Standalone non-circular verification suite for the preprint:
  'Momentum-Space Differential Operators for Hyperbolic-Kinetic Quantum Mechanics:
   Parity-Factored Wronskians, Zero-Tunneling Eigenfunctions, Toda Spectral Bijections,
   and Higher-Fold Degeneracies'

Reproduces every spectral eigenvalue, odd/even asymptotic root count, Wronskian residual,
eigenfunction shift residual, unitary time-evolution trace, SU(3)/SU(4) periodic Toda
comparison (including |H_3^Toda| norms and N=4 diabolical Berry holonomy), N=5 continuum
bound states, N=6 threefold and N=8 fourfold degeneracies & Berry holonomies, pure-ODE
O(hbar^2) WKB corrections, conformal Borel-Pade order convergence, and N=4 / N=6 / N=8
universal 4N Chebyshev action conservation laws using only NumPy, SciPy, and mpmath
(zero external project imports, zero warnings under `python3 -B -W error verify_paper.py`).
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import mpmath as mp
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh, eigvals
from scipy.optimize import brentq, least_squares, minimize, root
from scipy.sparse.linalg import LinearOperator, eigsh


# =============================================================================
# 1. Shared Momentum-Space Fourier DVR & Hermite Position Basis Builders
# =============================================================================

def build_parity_momentum_dvr(
    N: int,
    P: float,
    max_power: int = 6,
    hbar: float = 1.0,
) -> Dict[str, Any]:
    """Fourier momentum-space DVR on p in [-P, P) with exact even/odd parity blocks.

    Under exact Fourier duality x = i hbar d/dp, the operator H_N = 2 cosh(p) + W_N(x)
    becomes an N-th order ordinary differential operator with diagonal potential 2 cosh(p).
    """
    p = np.linspace(-P, P, N, endpoint=False)
    dp = 2.0 * P / N
    k = 2.0 * math.pi * np.fft.fftfreq(N, d=dp)
    F = np.fft.fft(np.eye(N)) / math.sqrt(N)
    Km = np.diag(2.0 * np.cosh(p))

    ev_vecs: List[np.ndarray] = []
    od_vecs: List[np.ndarray] = []
    e0 = np.zeros(N, dtype=np.float64)
    e0[0] = 1.0
    ev_vecs.append(e0)
    em = np.zeros(N, dtype=np.float64)
    em[N // 2] = 1.0
    ev_vecs.append(em)
    for j in range(1, N // 2):
        ve = np.zeros(N, dtype=np.float64)
        ve[j] = ve[N - j] = 1.0 / math.sqrt(2.0)
        vo = np.zeros(N, dtype=np.float64)
        vo[j] = 1.0 / math.sqrt(2.0)
        vo[N - j] = -1.0 / math.sqrt(2.0)
        ev_vecs.append(ve)
        od_vecs.append(vo)
    Pe = np.column_stack(ev_vecs)
    Po = np.column_stack(od_vecs)

    X_full: Dict[int, np.ndarray] = {}
    X_even: Dict[int, np.ndarray] = {}
    X_odd: Dict[int, np.ndarray] = {}
    for m in range(1, max_power + 1):
        diag_vals = (-hbar * k) ** m
        Xm = F.conj().T @ np.diag(diag_vals) @ F
        if m % 2 == 0:
            Xm_r = np.real(Xm)
            X_full[m] = Xm_r
            X_even[m] = Pe.T @ Xm_r @ Pe
            X_odd[m] = Po.T @ Xm_r @ Po
        else:
            X_full[m] = Xm

    return {
        "p": p,
        "dp": dp,
        "K_full": Km,
        "K_even": Pe.T @ Km @ Pe,
        "K_odd": Po.T @ Km @ Po,
        "Pe": Pe,
        "Po": Po,
        "X_full": X_full,
        "X_even": X_even,
        "X_odd": X_odd,
    }


def build_hermite_position_ops(
    M: int,
    *,
    hbar: float = 1.0,
    omega: float = 1.0,
    theta: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic matrix elements of 2 cosh(e^{-i theta} p) and e^{i theta} x
    in the harmonic-oscillator Hermite basis via shifted Gauss-Hermite quadrature.
    """
    alpha = np.exp(-1j * theta) * math.sqrt(hbar * omega)
    Q = M + 25
    nodes, weights = np.polynomial.hermite.hermgauss(Q)

    def _eval_herm_poly(u: np.ndarray) -> np.ndarray:
        H = np.zeros((M, len(u)), dtype=np.complex128)
        H[0] = math.pi ** (-0.25)
        if M > 1:
            H[1] = math.sqrt(2.0) * u * H[0]
        for n in range(1, M - 1):
            H[n + 1] = math.sqrt(2.0 / (n + 1.0)) * u * H[n] - math.sqrt(n / (n + 1.0)) * H[n - 1]
        return H

    Hp = _eval_herm_poly(nodes + 0.5 * alpha)
    Hm = _eval_herm_poly(nodes - 0.5 * alpha)
    pref = np.exp(0.25 * alpha * alpha)
    Kp = pref * ((Hp * weights) @ Hp.T)
    Km = pref * ((Hm * weights) @ Hm.T)
    idx = np.arange(M)
    phase = (1j) ** (idx[:, None] - idx[None, :])
    K = phase * (Kp + Km)
    a_off = np.sqrt(np.arange(1, M, dtype=np.float64))
    X = np.exp(1j * theta) * math.sqrt(hbar / (2.0 * omega)) * (np.diag(a_off, 1) + np.diag(a_off, -1))
    return K, X


def int_interval(xg: np.ndarray, f_arr: np.ndarray, a: float, b: float) -> float:
    """Exact piecewise-linear trapezoidal integral on [a, b] inserting exact endpoints."""
    mask = (xg > a) & (xg < b)
    xa = np.concatenate(([a], xg[mask], [b]))
    ya = np.concatenate(([float(np.interp(a, xg, f_arr))], f_arr[mask], [float(np.interp(b, xg, f_arr))]))
    return float(np.trapezoid(ya, xa))


def split_interval_probs(xg: np.ndarray, density: np.ndarray, cuts: Sequence[float]) -> List[float]:
    """Exact normalized well probabilities across intervals separated by exact cut points.

    Inserting interpolated boundary values at each cut point guarantees that the
    sub-interval integrals partition the total trapezoidal mass identically (sum == 1).
    """
    tot = float(np.trapezoid(density, xg))
    pts = [float(xg[0])] + [float(c) for c in cuts] + [float(xg[-1])]
    return [int_interval(xg, density, a, b) / tot for a, b in zip(pts[:-1], pts[1:])]


# =============================================================================
# 2. Standalone Conformal Borel-Pade Singularity Detector & Resummation
# =============================================================================

def _richardson_1_over_m(ms: Sequence[mp.mpf], vals: Sequence[mp.mpf]) -> mp.mpf:
    tab = list(vals)
    n = len(tab)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            xi = 1 / ms[i]
            xij = 1 / ms[i - j]
            tab[i] = (xij * tab[i] - xi * tab[i - 1]) / (xij - xi)
    return tab[-1]


def _diagonal_pade_poles(coeffs: Sequence[mp.mpf], order: int) -> Tuple[int, List[mp.mpc], bool]:
    limit = min(order, (len(coeffs) - 1) // 2)
    simple = range(1, min(6, limit) + 1)
    for degree, check_only in [(k, True) for k in simple] + [(k, False) for k in range(limit, 0, -1)]:
        try:
            p, q = mp.pade(coeffs, degree, degree)
        except (ZeroDivisionError, ValueError, TypeError):
            continue
        predicted = len(coeffs) >= 2 * degree + 3
        if predicted:
            for n in range(2 * degree + 1, len(coeffs)):
                terms = [v * coeffs[n - j] for j, v in enumerate(q)]
                if abs(mp.fsum(terms)) > mp.sqrt(mp.eps) * mp.fsum(abs(v) for v in terms):
                    predicted = False
                    break
        if check_only and not predicted:
            continue
        while len(q) > 1 and not q[-1]:
            q.pop()
        if len(q) == 1:
            if predicted:
                return degree, [], True
            continue
        denom = q[::-1]
        unit_roots: List[mp.mpf] = []
        for unit in (1, -1):
            while len(denom) > 1:
                quot = [denom[0]]
                for v in denom[1:]:
                    quot.append(v + unit * quot[-1])
                if abs(quot[-1]) > mp.sqrt(mp.eps) * sum(abs(v) for v in denom):
                    break
                denom = quot[:-1]
                unit_roots.append(mp.mpf(unit))
        try:
            roots = mp.polyroots(denom, maxsteps=300, extraprec=40) + unit_roots
        except (mp.mp.NoConvergence, ZeroDivisionError):
            continue
        roots = [
            r for r in roots
            if abs(mp.polyval(p[::-1], r)) > mp.sqrt(mp.eps) * mp.polyval([abs(v) for v in reversed(p)], abs(r))
        ]
        return degree, sorted(roots, key=abs), predicted
    return 0, [], False


def _tail_prediction_err(coeffs: Sequence[mp.mpf], start: int, pole: mp.mpc, is_real: bool) -> Optional[mp.mpf]:
    inv = 1 / pole
    errs: List[mp.mpf] = []
    for n in range(max(2, start), len(coeffs)):
        if is_real:
            terms = [coeffs[n], -mp.re(inv) * coeffs[n - 1]]
        else:
            terms = [coeffs[n], -2 * mp.re(inv) * coeffs[n - 1], abs(inv) ** 2 * coeffs[n - 2]]
        scale = sum(abs(t) for t in terms)
        if scale:
            errs.append(abs(sum(terms)) / scale)
    return sorted(errs)[(3 * len(errs) - 1) // 4] if len(errs) >= 2 else None


def detect_borel_singularity(coeffs: Sequence[mp.mpf], dps: int = 40) -> Dict[str, Any]:
    """Blind diagonal Padé Borel singularity detection across nested orders."""
    with mp.workdps(dps):
        cs = [mp.mpf(c) for c in coeffs]
        degree = len(cs) - 1
        order = min(max(1, min((degree - 2) // 2, 24)), degree // 2)
        check_order = max(1, 3 * order // 4)
        b = [v / mp.factorial(i) for i, v in enumerate(cs)]
        lower = b[: min(2 * check_order + 3, degree)]
        large_used, direct, predicted = _diagonal_pade_poles(b, order)
        small_used, earlier, low_predicted = _diagonal_pade_poles(lower, check_order)

        def is_real(z: mp.mpc) -> bool:
            return abs(mp.im(z)) <= mp.mpf("0.001") * abs(z)

        out: Dict[str, Any] = {
            "status": "inconclusive",
            "mode": "inconclusive",
            "S_lead": None,
            "S_lead_pade": None,
            "direct_poles": direct[:8],
        }
        can_compare = small_used < large_used
        for pole in direct:
            if not is_real(pole) and mp.im(pole) <= 0:
                continue
            comp = [p for p in earlier if is_real(p) == is_real(pole)]
            peer = min(comp, key=lambda p: abs(p - pole)) if comp else None
            if peer is None or abs(peer - pole) > mp.mpf("0.04") * abs(pole):
                continue
            exact_rec = low_predicted and predicted
            err = _tail_prediction_err(b, len(lower), peer, is_real(peer))
            if exact_rec or (can_compare and err is not None and err <= mp.mpf("0.12")):
                if is_real(pole):
                    anchor = mp.re(pole)
                    if not exact_rec:
                        samples = [(mp.mpf(i), b[i - 1] / b[i]) for i in range(2, len(b)) if b[i] and b[i - 1]]
                        if len(samples) >= 4 and all(r * anchor > 0 for _, r in samples[-4:]):
                            ms, ratios = zip(*samples[-12:])
                            est = _richardson_1_over_m(ms, ratios)
                            if abs(est - anchor) < mp.mpf("0.06") * abs(anchor):
                                anchor = est
                    out["status"] = "supported"
                    out["mode"] = "real_cut"
                    out["S_lead_pade"] = pole
                    out["S_lead"] = anchor
                else:
                    out["status"] = "supported"
                    out["mode"] = "two_cut"
                    out["S_lead_pade"] = pole
                    out["S_lead"] = pole
                return out
        return out


def conformal_borel_resum_standalone(
    coeffs: Sequence[mp.mpf],
    g: mp.mpf,
    S_real: Optional[mp.mpf] = None,
    dps: int = 35,
) -> Tuple[mp.mpf, mp.mpf]:
    """Conformal Borel-Padé resummation for Borel-summable (S_real < 0) Gevrey-1 series."""
    with mp.workdps(dps):
        cs = [mp.mpf(c) for c in coeffs]
        g_mp = mp.mpf(g)
        if S_real is None:
            info = detect_borel_singularity(cs, dps=max(dps, 40))
            if info["status"] != "supported" or info["mode"] != "real_cut":
                raise ValueError("Real Borel cut not supported")
            S_mp = mp.mpf(info["S_lead"])
        else:
            S_mp = mp.mpf(S_real)
        if S_mp >= 0:
            raise ValueError("Standalone resummation expects S_real < 0")

        N = len(cs) - 1
        b = [cs[n] / mp.factorial(n) for n in range(N + 1)]
        d = [mp.mpf(0)] * (N + 1)
        d[0] = b[0]
        for k in range(1, N + 1):
            scale = b[k] * ((-4 * S_mp) ** k)
            binom = mp.mpf(1)
            for j in range(0, N - k + 1):
                if j > 0:
                    binom = binom * (2 * k + j - 1) / j
                d[k + j] += scale * binom
        deg = (len(d) - 1) // 2
        p_num, q_den = mp.pade(d, deg, deg)

        def B_conf(z: mp.mpf) -> mp.mpf:
            s = mp.sqrt(1 - z / S_mp)
            w = (s - 1) / (s + 1)
            return mp.polyval(list(reversed(p_num)), w) / mp.polyval(list(reversed(q_den)), w)

        val = mp.quad(lambda t: mp.exp(-t) * B_conf(g_mp * t), [0, mp.inf])
        return val, S_mp


# =============================================================================
# 3. N = 2 Modified Mathieu & N = 3 Unbounded Cubic / SU(3) Toda
# =============================================================================

def h2_rayleigh_schrodinger_series(K_order: int = 22, dps: int = 55) -> List[mp.mpf]:
    """Rayleigh-Schrodinger hbar-series E_0(hbar) = 2 + sum_{k>=0} a_k hbar^{k+1} for H_2."""
    with mp.workdps(dps):
        M_even = K_order + 4
        P2 = mp.zeros(M_even, M_even)
        for j in range(M_even):
            n = 2 * j
            P2[j, j] = mp.mpf(2 * n + 1) / 2
            if j + 1 < M_even:
                val = -mp.sqrt((n + 1) * (n + 2)) / 2
                P2[j, j + 1] = val
                P2[j + 1, j] = val
        P_pow = {1: P2}
        for m in range(2, K_order + 2):
            P_pow[m] = P_pow[m - 1] * P2
        V = [None] + [P_pow[r + 1] * (mp.mpf(2) / mp.factorial(2 * r + 2)) for r in range(1, K_order + 1)]
        psi = [mp.zeros(M_even, 1) for _ in range(K_order + 1)]
        psi[0][0] = mp.mpf(1)
        E_ser = [mp.mpf(1)] + [mp.mpf(0)] * K_order
        for k in range(1, K_order + 1):
            Vsum = mp.zeros(M_even, 1)
            for r in range(1, k + 1):
                Vsum += V[r] * psi[k - r]
            E_ser[k] = Vsum[0]
            for j in range(1, M_even):
                acc = -Vsum[j]
                for r in range(1, k):
                    acc += E_ser[r] * psi[k - r][j]
                psi[k][j] = acc / mp.mpf(4 * j)
        return E_ser


def solve_su3_periodic_toda_ground_state(N_y: int = 44, N_z: int = 44, L: float = 8.0) -> float:
    """2D relative-coordinate ground state of the 3-particle periodic Toda lattice."""
    gy = np.linspace(-L, L, N_y, endpoint=False)
    gz = np.linspace(-L, L, N_z, endpoint=False)
    dy = 2.0 * L / N_y
    dz = 2.0 * L / N_z
    fy = 2.0 * math.pi * np.fft.fftfreq(N_y, d=dy)
    fz = 2.0 * math.pi * np.fft.fftfreq(N_z, d=dz)
    Fy = np.fft.fft(np.eye(N_y)) / math.sqrt(N_y)
    Fz = np.fft.fft(np.eye(N_z)) / math.sqrt(N_z)
    Ty = np.real(Fy.conj().T @ np.diag(fy ** 2) @ Fy)
    Tz = np.real(Fz.conj().T @ np.diag(fz ** 2) @ Fz)

    ev_z = []
    e0 = np.zeros(N_z)
    e0[0] = 1.0
    ev_z.append(e0)
    em = np.zeros(N_z)
    em[N_z // 2] = 1.0
    ev_z.append(em)
    for j in range(1, N_z // 2):
        v = np.zeros(N_z)
        v[j] = v[N_z - j] = 1.0 / math.sqrt(2.0)
        ev_z.append(v)
    Pz = np.column_stack(ev_z)
    Tz_e = Pz.T @ Tz @ Pz
    Nz_e = Pz.shape[1]

    Y, Z = np.meshgrid(gy, gz, indexing="ij")
    V_full = (
        np.exp(math.sqrt(2.0) * Y)
        + np.exp(-Y / math.sqrt(2.0) + math.sqrt(1.5) * Z)
        + np.exp(-Y / math.sqrt(2.0) - math.sqrt(1.5) * Z)
    )
    H_toda = 0.5 * (np.kron(Ty, np.eye(Nz_e)) + np.kron(np.eye(N_y), Tz_e))
    for j in range(N_y):
        Vj = Pz.T @ (V_full[j, :][:, None] * Pz)
        idx_j = j * Nz_e + np.arange(Nz_e)
        H_toda[np.ix_(idx_j, idx_j)] += Vj
    return float(eigh(H_toda, eigvals_only=True)[0])


# =============================================================================
# 4. N = 4 Plucker Compound-Matrix Shooting, QR Eigenfunctions, & SU(4) Toda
# =============================================================================

def shoot_n4_plucker(
    E: float,
    u: float,
    *,
    hbar: float = 1.0,
    p_max: float = 12.0,
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> Tuple[float, float, float, np.ndarray]:
    """Projective compound-matrix shooting on Lambda^2(C^4) (S^5) for
        hbar^4 psi'''' + u hbar^2 psi'' + (2 cosh(p) - E) psi = 0.
    Returns (D_plus, D_minus, lagrangian_invariant, Z_unit_at_0).
    """
    alpha = u / (hbar ** 2)
    inv_h4 = 1.0 / (hbar ** 4)
    q_max = (2.0 * math.cosh(p_max) - E) * inv_h4
    s_im = math.sqrt(max(4.0 * q_max - alpha * alpha, 1e-30))
    r1 = complex(-0.5 * alpha, 0.5 * s_im)
    r2 = complex(-0.5 * alpha, -0.5 * s_im)
    lams = [np.sqrt(r1), -np.sqrt(r1), np.sqrt(r2), -np.sqrt(r2)]
    dec = [z for z in lams if z.real < 0.0]
    assert len(dec) == 2
    l1, l2 = dec[0], dec[1]
    v1 = np.array([1.0, l1, l1 ** 2, l1 ** 3], dtype=np.complex128)
    v2 = np.array([1.0, l2, l2 ** 2, l2 ** 3], dtype=np.complex128)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    Z0 = np.real(np.array([v1[i] * v2[j] - v1[j] * v2[i] for i, j in pairs], dtype=np.complex128) / 1j)
    Z0 = Z0 / np.linalg.norm(Z0)

    def rhs(p: float, z: np.ndarray) -> np.ndarray:
        q = (2.0 * math.cosh(p) - E) * inv_h4
        z01, z02, z03, z12, z13, z23 = z
        dz = np.array([
            z02,
            z12 + z03,
            z13 - alpha * z02,
            z13,
            z23 + q * z01 - alpha * z12,
            q * z02,
        ], dtype=np.float64)
        proj = float(np.dot(z, dz) / np.dot(z, z))
        return dz - proj * z

    sol = solve_ivp(rhs, (p_max, 0.0), Z0, method="DOP853", rtol=rtol, atol=atol)
    zf = sol.y[:, -1]
    zf = zf / np.linalg.norm(zf)
    lag_inv = float(zf[2] - zf[3] + alpha * zf[0])
    return float(zf[4]), float(zf[1]), lag_inv, zf


def reconstruct_n4_eigenfunctions_ode(
    E: float,
    u: float,
    *,
    hbar: float = 1.0,
    p_max: float = 13.5,
    M_steps: int = 270,
    return_profiles: bool = False,
) -> Dict[str, Any]:
    """Abramov-Davey QR backward-forward sweep for exact degenerate N=4 eigenfunctions
    and direct position-space complex-shift verification.
    """
    alpha = u / (hbar ** 2)
    inv_h4 = 1.0 / (hbar ** 4)
    q_max = (2.0 * math.cosh(p_max) - E) * inv_h4
    s_im = math.sqrt(4.0 * q_max - alpha * alpha)
    r1 = complex(-0.5 * alpha, 0.5 * s_im)
    l1 = [z for z in (np.sqrt(r1), -np.sqrt(r1)) if z.real < 0.0][0]
    v1 = np.array([1.0, l1, l1 ** 2, l1 ** 3], dtype=np.complex128)
    U, _ = np.linalg.qr(np.column_stack([np.real(v1), np.imag(v1)]))

    def rhs(p: float, y: np.ndarray) -> np.ndarray:
        Y = y.reshape(4, 2)
        q = (2.0 * math.cosh(p) - E) * inv_h4
        dY = np.empty_like(Y)
        dY[0] = Y[1]
        dY[1] = Y[2]
        dY[2] = Y[3]
        dY[3] = -q * Y[0] - alpha * Y[2]
        return dY.ravel()

    ps = np.linspace(p_max, 0.0, M_steps + 1)
    Us: List[np.ndarray] = [U]
    Rs: List[np.ndarray] = []
    for j in range(M_steps):
        sol = solve_ivp(rhs, (ps[j], ps[j + 1]), U.ravel(), method="DOP853", rtol=1e-13, atol=1e-15)
        U, R = np.linalg.qr(sol.y[:, -1].reshape(4, 2))
        Us.append(U)
        Rs.append(R)

    U0 = Us[-1]
    _, se, vte = np.linalg.svd(U0[[1, 3], :])
    _, so, vto = np.linalg.svd(U0[[0, 2], :])
    c_even = vte[-1]
    c_odd = vto[-1]

    def _sweep(c_end: np.ndarray) -> np.ndarray:
        cs: List[np.ndarray] = [np.empty(2)] * (M_steps + 1)
        cs[M_steps] = c_end.copy()
        c = c_end.copy()
        for j in range(M_steps - 1, -1, -1):
            c = np.linalg.solve(Rs[j], c)
            cs[j] = c.copy()
        vals = np.array([(Us[j] @ cs[j])[0] for j in range(M_steps + 1)], dtype=np.float64)
        return vals[::-1]

    p_pos = ps[::-1]
    dp = float(p_pos[1] - p_pos[0])
    tp_e_pos = _sweep(c_even)
    tp_o_pos = _sweep(c_odd)

    p_full = np.concatenate([-p_pos[:0:-1], p_pos])
    tp_e = np.concatenate([tp_e_pos[:0:-1], tp_e_pos])
    tp_o = np.concatenate([-tp_o_pos[:0:-1], tp_o_pos])
    tp_e /= math.sqrt(float(np.trapezoid(tp_e ** 2, p_full)))
    tp_o /= math.sqrt(float(np.trapezoid(tp_o ** 2, p_full)))

    xg = np.linspace(-6.0, 6.0, 601)
    Emat = np.exp(1j * np.outer(xg, p_full) / hbar) * (dp / math.sqrt(2.0 * math.pi * hbar))
    psi_p = np.real(Emat @ tp_e)
    psi_m = np.real(Emat @ (-1j * tp_o))

    x0 = math.sqrt(u / 2.0)
    idx_r = int(np.argmin(np.abs(xg - x0)))
    if psi_p[idx_r] < 0.0:
        psi_p = -psi_p
        tp_e = -tp_e
    if psi_m[idx_r] > 0.0:
        psi_m = -psi_m
        tp_o = -tp_o

    psi_L = (psi_p + psi_m) / math.sqrt(2.0)
    psi_R = (psi_p - psi_m) / math.sqrt(2.0)
    mask_L = xg <= 0.0
    norm_L = float(np.trapezoid(psi_L ** 2, xg))
    P_L = float(np.trapezoid(psi_L[mask_L] ** 2, xg[mask_L]) / norm_L)

    x_chk = np.linspace(-3.5, 3.5, 71)
    tp_L = (tp_e - 1j * tp_o) / math.sqrt(2.0)

    def _eval_complex(z_arr: np.ndarray, tp: np.ndarray) -> np.ndarray:
        return (np.exp(1j * np.outer(z_arr, p_full) / hbar) @ tp) * (dp / math.sqrt(2.0 * math.pi * hbar))

    p0 = _eval_complex(x_chk, tp_L)
    ppi = _eval_complex(x_chk + 1j * hbar, tp_L)
    pmi = _eval_complex(x_chk - 1j * hbar, tp_L)
    res_shift = ppi + pmi + (x_chk ** 4 - u * x_chk ** 2 - E) * p0
    rel_res = float(np.max(np.abs(res_shift))) / float(np.max(np.abs(p0)))

    out: Dict[str, Any] = {
        "even_min_sv": float(se[-1]),
        "odd_min_sv": float(so[-1]),
        "P_L": P_L,
        "leakage": 1.0 - P_L,
        "shift_rel_res_psi_L": rel_res,
        "momentum_tail": float(abs(tp_e[-1])),
    }
    if return_profiles:
        out.update({
            "x_grid": xg,
            "psi_plus": psi_p,
            "psi_minus": psi_m,
            "psi_L": psi_L,
            "psi_R": psi_R,
        })
    return out


def solve_su4_periodic_toda_cosh_basis(
    *,
    N_grid: int = 120,
    L: float = 8.0,
    M1: int = 28,
    M2e: int = 14,
    k_eigs: int = 12,
) -> Tuple[np.ndarray, List[Tuple[float, float]], np.ndarray, np.ndarray]:
    """3D relative-coordinate SU(4) periodic Toda lattice in the 1D cosh-eigenbasis.

    Diagonalizes H_2^Toda in the even-(y_2, y_3) subsector of C_4^2 = +1 and computes
    H_4^Toda expectations, exchange-involution eigenvalues S for (y_1, y_2, y_3) -> (-y_1, y_3, y_2),
    and |H_3^Toda| = ||H_3^Toda |psi_{ee}>||_2 (mapping (+,+) -> (-,-)).
    """
    g = np.linspace(-L, L, N_grid, endpoint=False)
    dx = 2.0 * L / N_grid
    f = 2.0 * math.pi * np.fft.fftfreq(N_grid, d=dx)
    F = np.fft.fft(np.eye(N_grid)) / math.sqrt(N_grid)
    T_full = np.real(F.conj().T @ np.diag(0.5 * f ** 2) @ F)
    P_full = F.conj().T @ np.diag(f) @ F
    P2_full = 2.0 * T_full
    P4_full = np.real(F.conj().T @ np.diag(f ** 4) @ F)
    D_full = np.real(1j * P_full)

    ev_vecs: List[np.ndarray] = []
    od_vecs: List[np.ndarray] = []
    e0 = np.zeros(N_grid)
    e0[0] = 1.0
    ev_vecs.append(e0)
    em = np.zeros(N_grid)
    em[N_grid // 2] = 1.0
    ev_vecs.append(em)
    for j in range(1, N_grid // 2):
        ve = np.zeros(N_grid)
        ve[j] = ve[N_grid - j] = 1.0 / math.sqrt(2.0)
        vo = np.zeros(N_grid)
        vo[j] = 1.0 / math.sqrt(2.0)
        vo[N_grid - j] = -1.0 / math.sqrt(2.0)
        ev_vecs.append(ve)
        od_vecs.append(vo)
    Pe = np.column_stack(ev_vecs)
    Po = np.column_stack(od_vecs)

    V_ref = np.diag(2.0 * np.cosh(g))
    _, Ve_ref = eigh(Pe.T @ (T_full + V_ref) @ Pe)
    _, Vo_ref = eigh(Po.T @ (T_full + V_ref) @ Po)
    B1 = np.column_stack([Pe @ Ve_ref[:, : M1 // 2], Po @ Vo_ref[:, : M1 // 2]])
    B2 = Pe @ Ve_ref[:, :M2e]
    B2o = Po @ Vo_ref[:, :M2e]

    T1 = B1.T @ T_full @ B1
    Ep1 = B1.T @ (np.exp(g)[:, None] * B1)
    Em1 = B1.T @ (np.exp(-g)[:, None] * B1)
    T2 = B2.T @ T_full @ B2
    C2 = B2.T @ ((2.0 * np.cosh(g))[:, None] * B2)
    s1_signs = np.array([1.0] * (M1 // 2) + [-1.0] * (M1 // 2))
    dim = M1 * M2e * M2e

    def matvec(v: np.ndarray) -> np.ndarray:
        X = v.reshape(M1, M2e, M2e)
        Y = np.tensordot(T1, X, axes=(1, 0))
        Y += np.einsum("ac,icb->iab", T2, X)
        Y += np.einsum("bd,iad->iab", T2, X)
        tmp1 = np.tensordot(Ep1, X, axes=(1, 0))
        Y += np.einsum("bd,iad->iab", C2, tmp1)
        tmp2 = np.tensordot(Em1, X, axes=(1, 0))
        Y += np.einsum("ac,icb->iab", C2, tmp2)
        return Y.ravel()

    op = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    evals, evecs = eigsh(op, k=k_eigs, which="SA", tol=1e-13)
    idx = np.argsort(evals)
    evals, evecs = evals[idx], evecs[:, idx]

    P1_sq = B1.T @ P2_full @ B1
    P1_4 = B1.T @ P4_full @ B1
    P2_sq = B2.T @ P2_full @ B2
    P2_4 = B2.T @ P4_full @ B2
    P1_sq_Ep = B1.T @ (P2_full @ (np.exp(g)[:, None] * B1))
    P1_sq_Em = B1.T @ (P2_full @ (np.exp(-g)[:, None] * B1))
    D1_Ep = B1.T @ (D_full @ (np.exp(g)[:, None] * B1))
    D1_Em = B1.T @ (D_full @ (np.exp(-g)[:, None] * B1))
    E2p_2m = B1.T @ ((2.0 * np.cosh(2.0 * g))[:, None] * B1)
    P2_sq_C = B2.T @ (P2_full @ ((2.0 * np.cosh(g))[:, None] * B2))
    D2_S = B2.T @ (D_full @ ((2.0 * np.sinh(g))[:, None] * B2))

    # Operators for -i H_3^Toda = D_1 D_2 D_3 - 2 e^{y_1} sinh(y_3) D_2 + 2 e^{-y_1} sinh(y_2) D_3
    # mapping (+,+) -> (-,-) in (y_2, y_3) parity:
    D1_op = B1.T @ D_full @ B1
    D2_oe = B2o.T @ D_full @ B2
    S2_oe = B2o.T @ ((2.0 * np.sinh(g))[:, None] * B2)

    h4_stats: List[Tuple[float, float]] = []
    s_parities = np.empty(k_eigs, dtype=np.float64)
    h3_mags = np.empty(k_eigs, dtype=np.float64)
    for m in range(k_eigs):
        X = evecs[:, m].reshape(M1, M2e, M2e)
        X_S = np.transpose(s1_signs[:, None, None] * X, (0, 2, 1))
        s_parities[m] = float(np.sum(X * X_S))
        Y_h3 = (
            np.einsum("ai,bj,ck,ijk->abc", D1_op, D2_oe, D2_oe, X)
            - np.einsum("ai,bj,ck,ijk->abc", Ep1, D2_oe, S2_oe, X)
            + np.einsum("ai,bj,ck,ijk->abc", Em1, S2_oe, D2_oe, X)
        )
        h3_mags[m] = float(np.linalg.norm(Y_h3))
        Y = (1.0 / 16.0) * (
            np.tensordot(P1_4, X, axes=(1, 0))
            + np.einsum("ac,icb->iab", P2_4, X)
            + np.einsum("bd,iad->iab", P2_4, X)
            - 2.0 * np.einsum("ac,icb->iab", P2_sq, np.tensordot(P1_sq, X, axes=(1, 0)))
            - 2.0 * np.einsum("bd,iad->iab", P2_sq, np.tensordot(P1_sq, X, axes=(1, 0)))
            - 2.0 * np.einsum("bd,iad->iab", P2_sq, np.einsum("ac,icb->iab", P2_sq, X))
        )
        Y += -0.25 * np.einsum("ac,icb->iab", P2_sq, np.einsum("bd,iad->iab", C2, np.tensordot(Ep1, X, axes=(1, 0))))
        Y += 0.25 * np.einsum("bd,iad->iab", C2, np.tensordot(P1_sq_Ep, X, axes=(1, 0)))
        Y += 0.25 * np.einsum("bd,iad->iab", P2_sq_C, np.tensordot(Ep1, X, axes=(1, 0)))
        Y += 0.50 * np.einsum("bd,iad->iab", D2_S, np.tensordot(D1_Ep, X, axes=(1, 0)))
        Y += -0.25 * np.einsum("bd,iad->iab", P2_sq, np.einsum("ac,icb->iab", C2, np.tensordot(Em1, X, axes=(1, 0))))
        Y += 0.25 * np.einsum("ac,icb->iab", C2, np.tensordot(P1_sq_Em, X, axes=(1, 0)))
        Y += 0.25 * np.einsum("ac,icb->iab", P2_sq_C, np.tensordot(Em1, X, axes=(1, 0)))
        Y += -0.50 * np.einsum("ac,icb->iab", D2_S, np.tensordot(D1_Em, X, axes=(1, 0)))
        Y += np.tensordot(E2p_2m, X, axes=(1, 0))
        val = float(np.sum(X * Y))
        std = float(np.linalg.norm(Y - val * X))
        h4_stats.append((val, std))

    return evals, h4_stats, s_parities, h3_mags


# =============================================================================
# 5. N = 5 & N = 6 QR Subspace Shooting
# =============================================================================

def shoot_n5_subspace(
    E: float,
    u3: float,
    u1: float,
    *,
    p_max: float = 12.0,
    n_steps: int = 48,
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> Tuple[np.ndarray, np.ndarray]:
    """QR backward shooting of the 2D decaying subspace V_+ in C^5 for H_5."""
    q_max = 2.0 * math.cosh(p_max) - E
    rts = np.roots([1.0, 0.0, u3, 0.0, u1, -1j * q_max])
    dec = sorted([z for z in rts if z.real < -1e-6], key=lambda z: z.imag)
    assert len(dec) == 2
    U, _ = np.linalg.qr(np.column_stack([np.array([1.0, l, l ** 2, l ** 3, l ** 4], dtype=np.complex128) for l in dec]))

    def rhs(p: float, y: np.ndarray) -> np.ndarray:
        Y = y.reshape(5, 2)
        q = 2.0 * math.cosh(p) - E
        dY = np.empty_like(Y)
        dY[0] = Y[1]
        dY[1] = Y[2]
        dY[2] = Y[3]
        dY[3] = Y[4]
        dY[4] = 1j * q * Y[0] - u1 * Y[1] - u3 * Y[3]
        return dY.ravel()

    ps = np.linspace(p_max, 0.0, n_steps + 1)
    for j in range(n_steps):
        sol = solve_ivp(rhs, (ps[j], ps[j + 1]), U.ravel(), method="DOP853", rtol=rtol, atol=atol)
        U, _ = np.linalg.qr(sol.y[:, -1].reshape(5, 2))

    P5 = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    V = P5[:, None] * np.conj(U)
    D = (U @ U.conj().T) - (V @ V.conj().T)
    sv = np.linalg.svd(U.conj().T @ V, compute_uv=False)
    return D, sv


def shoot_n6_subspace(
    E: float,
    u4: float,
    u2: float,
    *,
    p_max: float = 12.0,
    n_steps: int = 48,
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """QR backward shooting of the 3D decaying Lagrangian subspace V_+ in R^6 for H_6."""
    q_max = 2.0 * math.cosh(p_max) - E
    rts = np.roots([1.0, 0.0, u4, 0.0, u2, 0.0, -q_max])
    dec = sorted([z for z in rts if z.real < 0.0], key=lambda z: (z.real, z.imag))
    assert len(dec) == 3
    real_r = [z for z in dec if abs(z.imag) < 1e-9]
    cplx_r = [z for z in dec if z.imag > 1e-9]
    cols = []
    for l in real_r:
        r = l.real
        cols.append(np.array([1.0, r, r ** 2, r ** 3, r ** 4, r ** 5], dtype=np.float64))
    for l in cplx_r:
        v = np.array([1.0, l, l ** 2, l ** 3, l ** 4, l ** 5], dtype=np.complex128)
        cols.append(np.real(v))
        cols.append(np.imag(v))
    U, _ = np.linalg.qr(np.column_stack(cols))

    def rhs(p: float, y: np.ndarray) -> np.ndarray:
        Y = y.reshape(6, 3)
        q = 2.0 * math.cosh(p) - E
        dY = np.empty_like(Y)
        dY[0] = Y[1]
        dY[1] = Y[2]
        dY[2] = Y[3]
        dY[3] = Y[4]
        dY[4] = Y[5]
        dY[5] = q * Y[0] - u2 * Y[2] - u4 * Y[4]
        return dY.ravel()

    ps = np.linspace(p_max, 0.0, n_steps + 1)
    for j in range(n_steps):
        sol = solve_ivp(rhs, (ps[j], ps[j + 1]), U.ravel(), method="DOP853", rtol=rtol, atol=atol)
        U, _ = np.linalg.qr(sol.y[:, -1].reshape(6, 3))

    J = np.zeros((6, 6), dtype=np.float64)
    J[0, 5] = -1.0; J[5, 0] = 1.0
    J[1, 4] = 1.0; J[4, 1] = -1.0
    J[2, 3] = -1.0; J[3, 2] = 1.0
    J[0, 3] -= u4; J[3, 0] += u4
    J[1, 2] += u4; J[2, 1] -= u4
    J[0, 1] -= u2; J[1, 0] += u2
    lag_err = float(np.max(np.abs(U.T @ J @ U)))

    M_e = U[[0, 2, 4], :]
    M_o = U[[1, 3, 5], :]
    B = M_e @ M_o.T
    s_even = np.linalg.svd(M_o, compute_uv=False)
    s_odd = np.linalg.svd(M_e, compute_uv=False)
    return B, s_even, s_odd, lag_err


def shoot_n8_subspace(
    E: float,
    u6: float,
    u4: float,
    u2: float,
    *,
    p_max: float = 13.5,
    n_steps: int = 68,
    rtol: float = 1e-13,
    atol: float = 1e-15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """QR backward shooting of the 4D decaying Lagrangian subspace V_+ in R^8 for H_8:
        psi^(8) + u6 psi^(6) + u4 psi^(4) + u2 psi'' + (2 cosh(p) - E) psi = 0.
    Returns (B = M_e M_o^T, s_even, s_odd, lagrangian_invariant_err).
    """
    q_max = 2.0 * math.cosh(p_max) - E
    rts = np.roots([1.0, 0.0, u6, 0.0, u4, 0.0, u2, 0.0, q_max])
    dec = sorted([z for z in rts if z.real < 0.0], key=lambda z: (z.real, z.imag))
    assert len(dec) == 4
    cols: List[np.ndarray] = []
    for l in [z for z in dec if abs(z.imag) <= 1e-9]:
        cols.append(np.array([l.real ** k for k in range(8)], dtype=np.float64))
    for l in [z for z in dec if z.imag > 1e-9]:
        v = np.array([l ** k for k in range(8)], dtype=np.complex128)
        cols.append(np.real(v))
        cols.append(np.imag(v))
    U, _ = np.linalg.qr(np.column_stack(cols))

    def rhs(p: float, y: np.ndarray) -> np.ndarray:
        Y = y.reshape(8, 4)
        q = 2.0 * math.cosh(p) - E
        dY = np.empty_like(Y)
        dY[:7] = Y[1:]
        dY[7] = -q * Y[0] - u2 * Y[2] - u4 * Y[4] - u6 * Y[6]
        return dY.ravel()

    ps = np.linspace(p_max, 0.0, n_steps + 1)
    for j in range(n_steps):
        sol = solve_ivp(rhs, (ps[j], ps[j + 1]), U.ravel(), method="DOP853", rtol=rtol, atol=atol)
        U, _ = np.linalg.qr(sol.y[:, -1].reshape(8, 4))

    J = np.zeros((8, 8), dtype=np.float64)
    for k, coeff in ((4, 1.0), (3, u6), (2, u4), (1, u2)):
        for j in range(k):
            sgn = ((-1.0) ** j) * coeff
            i1, i2 = j, 2 * k - 1 - j
            J[i1, i2] += sgn
            J[i2, i1] -= sgn
    lag_err = float(np.max(np.abs(U.T @ J @ U)))

    M_e = U[[0, 2, 4, 6], :]
    M_o = U[[1, 3, 5, 7], :]
    B = M_e @ M_o.T
    s_even = np.linalg.svd(M_o, compute_uv=False)
    s_odd = np.linalg.svd(M_e, compute_uv=False)
    return B, s_even, s_odd, lag_err


# =============================================================================
# 6. Pure-ODE O(hbar^2) Exact WKB, Perturbation Series & Chebyshev Actions
# =============================================================================

def d2_dE2(fn: Callable[[float], float], E: float, h: float = 1e-3) -> float:
    return (fn(E + h) - 2.0 * fn(E) + fn(E - h)) / (h * h)


def dw_phi0_and_phi2(u: float, E: float) -> Tuple[float, float]:
    """Leading deep-barrier phase Phi_0 and O(hbar^2) correction Phi_2 for H_4."""
    def _phi0(ev: float) -> float:
        x_in = math.sqrt(0.5 * (u - math.sqrt(u * u + 4.0 * (ev + 2.0))))
        v, _ = quad(lambda x: math.acosh(0.5 * (x ** 4 - u * x ** 2 - ev)), -x_in, x_in, epsabs=1e-12, epsrel=1e-12)
        return v

    def _G(ev: float) -> float:
        x_in = math.sqrt(0.5 * (u - math.sqrt(u * u + 4.0 * (ev + 2.0))))
        def _integrand(x: float) -> float:
            ch = 0.5 * (x ** 4 - u * x ** 2 - ev)
            return (12.0 * x * x - 2.0 * u) * math.sqrt(max(0.0, ch * ch - 1.0))
        v, _ = quad(_integrand, -x_in, x_in, epsabs=1e-12, epsrel=1e-12)
        return v

    phi0 = _phi0(E)
    phi2 = (1.0 / 12.0) * d2_dE2(_G, E, h=1e-3)
    return phi0, phi2


def dw_classical_actions(u: float) -> Tuple[complex, Optional[float]]:
    """Exact classical barrier bion action S_bion(u) = 2 S_inst(u) and complex-momentum loop -S_loop(u)."""
    x0 = math.sqrt(u / 2.0)
    def _p_bar(x: float) -> complex:
        arg = 1.0 - 0.5 * (x * x - 0.5 * u) ** 2
        if arg >= -1.0:
            return complex(math.acos(min(1.0, arg)), 0.0)
        return complex(math.pi, math.acosh(-arg))

    if abs(u - 4.0) < 1e-12:
        # Cusp-free exact parametrization at the u = 4 Chebyshev collision threshold
        s_bion, _ = quad(lambda a: 8.0 * math.sqrt(2.0 - 2.0 * math.sin(a)), 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13)
        s_loop, _ = quad(
            lambda a: 4.0 * (math.sqrt(2.0 + 2.0 * math.sin(a)) - math.sqrt(2.0 - 2.0 * math.sin(a))),
            0.0,
            0.5 * math.pi,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        return complex(s_bion, 0.0), -s_loop

    if u < 4.0:
        s1_re, _ = quad(lambda x: _p_bar(x).real, -x0, x0, epsabs=1e-12, epsrel=1e-12)
        return complex(2.0 * s1_re, 0.0), None

    # Deep regime u > 4: split at exact turning points +- x_c where (x^2 - u/2)^2 = 4
    xc = math.sqrt(0.5 * u - 2.0)
    s_in_re = 2.0 * math.pi * xc
    s_in_im, _ = quad(lambda x: math.acosh(0.5 * (x * x - 0.5 * u) ** 2 - 1.0), -xc, xc, epsabs=1e-12, epsrel=1e-12)
    s_out_re, _ = quad(lambda x: math.acos(1.0 - 0.5 * (x * x - 0.5 * u) ** 2), xc, x0, epsabs=1e-12, epsrel=1e-12)
    s_bion = 2.0 * complex(s_in_re + 2.0 * s_out_re, s_in_im)
    s_loop, _ = quad(
        lambda a: 4.0 * (math.sqrt(0.5 * u + 2.0 * math.sin(a)) - math.sqrt(0.5 * u - 2.0 * math.sin(a))),
        0.0,
        0.5 * math.pi,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return s_bion, -s_loop


def h4_double_well_pert_series(u_val: float, K_hbar: int = 18, dps: int = 50) -> List[mp.mpf]:
    """Rayleigh-Schrodinger perturbation series around x_0 = sqrt(u/2) for H_4."""
    with mp.workdps(dps):
        u = mp.mpf(u_val)
        w = mp.sqrt(2 * u)
        x0 = mp.sqrt(u / 2)
        max_g = 2 * K_hbar
        inv_sqrt2w = 1 / mp.sqrt(2 * w)

        def _apply_Q(v: List[mp.mpf]) -> List[mp.mpf]:
            out = [mp.mpf(0)] * (len(v) + 1)
            for j, c in enumerate(v):
                if c == 0:
                    continue
                if j > 0:
                    out[j - 1] += c * mp.sqrt(j)
                out[j + 1] += c * mp.sqrt(j + 1)
            return out

        def _apply_P2(v: List[mp.mpf]) -> List[mp.mpf]:
            out = [mp.mpf(0)] * (len(v) + 2)
            for j, c in enumerate(v):
                if c == 0:
                    continue
                out[j] += c * (2 * j + 1)
                if j >= 2:
                    out[j - 2] -= c * mp.sqrt(j * (j - 1))
                out[j + 2] -= c * mp.sqrt((j + 1) * (j + 2))
            return out

        c_y3 = (4 * x0 / w) * (inv_sqrt2w ** 3)
        c_y4 = (1 / w) * (inv_sqrt2w ** 4)
        c_pm = {m: (mp.mpf(2) / (w * mp.factorial(2 * m))) * ((w / 2) ** m) for m in range(2, K_hbar + 2)}

        def _apply_W(r: int, v: List[mp.mpf]) -> List[mp.mpf]:
            if r == 1:
                return [c_y3 * val for val in _apply_Q(_apply_Q(_apply_Q(v)))]
            if r == 2:
                tq = _apply_Q(_apply_Q(_apply_Q(_apply_Q(v))))
                tp = _apply_P2(_apply_P2(v))
                out = [mp.mpf(0)] * max(len(tq), len(tp))
                for j, val in enumerate(tq):
                    out[j] += c_y4 * val
                for j, val in enumerate(tp):
                    out[j] += c_pm[2] * val
                return out
            if r % 2 == 0:
                m = r // 2 + 1
                t = v
                for _ in range(m):
                    t = _apply_P2(t)
                cm = c_pm[m]
                return [cm * val for val in t]
            return []

        psi: List[List[mp.mpf]] = [[mp.mpf(1)]]
        E_g: List[mp.mpf] = [mp.mpf(1)]
        for n in range(1, max_g + 1):
            Vsum: List[mp.mpf] = []
            for r in range(1, n + 1):
                if r > 2 and r % 2 == 1:
                    continue
                term = _apply_W(r, psi[n - r])
                if len(term) > len(Vsum):
                    Vsum.extend([mp.mpf(0)] * (len(term) - len(Vsum)))
                for j, val in enumerate(term):
                    Vsum[j] += val
            E_g.append(Vsum[0] if Vsum else mp.mpf(0))
            L = max([len(Vsum)] + [len(psi[n - r]) for r in range(1, n) if E_g[r] != 0])
            pn = [mp.mpf(0)] * L
            for j in range(1, L):
                acc = -(Vsum[j] if j < len(Vsum) else mp.mpf(0))
                for r in range(1, n):
                    if E_g[r] != 0 and j < len(psi[n - r]):
                        acc += E_g[r] * psi[n - r][j]
                pn[j] = acc / mp.mpf(2 * j)
            while len(pn) > 1 and pn[-1] == 0:
                pn.pop()
            psi.append(pn)
        return [w * E_g[2 * k] for k in range(K_hbar + 1)]


# =============================================================================
# 7. Full Non-Circular Verification Runner
# =============================================================================

class CheckCounter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: List[str] = []

    def check(self, cond: bool, label: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failed.append(label)
            raise AssertionError(f"CHECK FAILED: {label}")


def run_all_verifications() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cc = CheckCounter()
    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # A. Section II: N=2 Sturm-Liouville non-degeneracy, dual-basis & Borel-Pade
    # -------------------------------------------------------------------------
    K_h2, X_h2 = build_hermite_position_ops(50, hbar=1.0)
    e2_herm = eigh(np.real(K_h2 + X_h2 @ X_h2), eigvals_only=True)[:5]
    dvr2 = build_parity_momentum_dvr(N=160, P=14.0, max_power=2, hbar=1.0)
    e2_mom = eigh(dvr2["K_full"] + dvr2["X_full"][2], eigvals_only=True)[:5]
    h2_basis_err = float(np.max(np.abs(e2_herm - e2_mom)))
    cc.check(h2_basis_err < 1e-11, f"N=2 Hermite vs momentum DVR ({h2_basis_err:.2e})")

    e2_even = eigh(dvr2["K_even"] + dvr2["X_even"][2], eigvals_only=True)[:3]
    e2_odd = eigh(dvr2["K_odd"] + dvr2["X_odd"][2], eigvals_only=True)[:3]
    n2_min_gap = float(np.min(np.abs(e2_odd - e2_even)))
    cc.check(abs(n2_min_gap - 2.22595137) < 1e-5, f"N=2 min parity gap ({n2_min_gap:.6f})")

    e2_ser = h2_rayleigh_schrodinger_series(K_order=22, dps=55)
    bp_h2 = detect_borel_singularity(e2_ser, dps=45)
    s_lead_h2 = float(mp.re(bp_h2["S_lead_pade"]))
    cc.check(bp_h2["mode"] == "real_cut" and abs(s_lead_h2 - (-16.0)) < 0.02, f"N=2 Borel pole ({s_lead_h2:.4f})")

    h2_resum = []
    for hb in (1.0, 2.0, 4.0):
        d2h = build_parity_momentum_dvr(N=160, P=14.0, max_power=2, hbar=hb)
        e_ex = float(eigh(d2h["K_full"] + d2h["X_full"][2], eigvals_only=True)[0])
        raw_n22 = float(2 + sum(e2_ser[j] * (mp.mpf(hb) ** (j + 1)) for j in range(len(e2_ser))))
        cbp_val, _ = conformal_borel_resum_standalone(e2_ser, mp.mpf(hb), S_real=None, dps=40)
        e_cbp = float(2 + mp.mpf(hb) * cbp_val)
        raw_err = abs(raw_n22 - e_ex)
        cbp_err = abs(e_cbp - e_ex)
        cc.check(cbp_err < 1e-11, f"N=2 conformal Borel-Pade hbar={hb} err={cbp_err:.2e}")
        h2_resum.append((hb, e_ex, raw_err, cbp_err, raw_err / cbp_err))

    # Algebraic identity checks for N=2, N=4, N=6, N=8 parity Wronskians + odd/even characteristic root counts
    for m_ord in (1, 2, 3, 4):
        rts_even = np.roots([(-1) ** m_ord] + [0] * (2 * m_ord - 1) + [1])
        n_dec = sum(1 for z in rts_even if z.real < -1e-9)
        n_gro = sum(1 for z in rts_even if z.real > 1e-9)
        n_im = sum(1 for z in rts_even if abs(z.real) <= 1e-9)
        cc.check(n_dec == m_ord and n_gro == m_ord and n_im == 0, f"Even N={2*m_ord} root split ({n_dec},{n_im},{n_gro})")

        rts_odd = np.roots([1j * ((-1) ** m_ord)] + [0] * (2 * m_ord) + [1])
        n_dec_o = sum(1 for z in rts_odd if z.real < -1e-9)
        n_gro_o = sum(1 for z in rts_odd if z.real > 1e-9)
        im_roots_o = [z for z in rts_odd if abs(z.real) <= 1e-9]
        cc.check(
            n_dec_o == m_ord and n_gro_o == m_ord and len(im_roots_o) == 1 and abs(im_roots_o[0] - 1j) < 1e-12,
            f"Odd N={2*m_ord+1} root split m decaying + 1 oscillatory (+i) + m growing",
        )

    rng = np.random.default_rng(20261207)
    for _ in range(10):
        v2 = rng.normal(size=2)
        P2v = np.array([v2[0], -v2[1]])
        cc.check(abs(np.linalg.det(np.column_stack([v2, P2v])) - (-2.0 * v2[0] * v2[1])) < 1e-13, "N=2 Wronskian identity")

        V4 = rng.normal(size=(4, 2))
        P4 = np.diag([1.0, -1.0, 1.0, -1.0])
        det_w4 = np.linalg.det(np.hstack([V4, P4 @ V4]))
        dm4 = np.linalg.det(V4[[0, 2], :])
        dp4 = np.linalg.det(V4[[1, 3], :])
        cc.check(abs(det_w4 - (-4.0 * dm4 * dp4)) < 1e-12, "N=4 Wronskian identity")

        V6 = rng.normal(size=(6, 3))
        P6 = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        det_w6 = np.linalg.det(np.hstack([V6, P6 @ V6]))
        dm6 = np.linalg.det(V6[[0, 2, 4], :])
        dp6 = np.linalg.det(V6[[1, 3, 5], :])
        cc.check(abs(det_w6 - (8.0 * dm6 * dp6)) < 1e-11, "N=6 Wronskian identity")

        V8 = rng.normal(size=(8, 4))
        P8 = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        det_w8 = np.linalg.det(np.hstack([V8, P8 @ V8]))
        dm8 = np.linalg.det(V8[[0, 2, 4, 6], :])
        dp8 = np.linalg.det(V8[[1, 3, 5, 7], :])
        cc.check(abs(det_w8 - (16.0 * dm8 * dp8)) < 1e-10, "N=8 Wronskian identity")

    results["N2"] = {"basis_err": h2_basis_err, "min_gap": n2_min_gap, "S_lead": s_lead_h2, "resum": h2_resum}

    # -------------------------------------------------------------------------
    # B. Section III: N=4 Plucker shooting, QR eigenfunctions, Rabi evolution,
    #                 SU(4) periodic Toda bijection & zero-symmetry diabolical point
    # -------------------------------------------------------------------------
    g_guesses = [
        (1, 6.56, -4.73),
        (2, 8.69, -12.03),
        (3, 10.94, -22.31),
        (4, 13.30, -35.87),
    ]
    n4_ground = []
    for k, u_g, E_g in g_guesses:
        r12 = root(lambda x: np.array(shoot_n4_plucker(x[0], x[1], p_max=12.0)[:2]), [E_g, u_g], tol=1e-15)
        E_s, u_s = float(r12.x[0]), float(r12.x[1])
        dp13, dm13, lag13, _ = shoot_n4_plucker(E_s, u_s, p_max=13.0)
        cc.check(abs(dp13) < 1e-15 and abs(dm13) < 1e-15, f"N=4 ground k={k} D+- < 1e-15")
        cc.check(abs(lag13) < 5e-16, f"N=4 ground k={k} Lag inv < 5e-16")
        wf = reconstruct_n4_eigenfunctions_ode(E_s, u_s, p_max=13.5, M_steps=270)
        cc.check(wf["shift_rel_res_psi_L"] < 2e-13, f"N=4 ground k={k} shift res ({wf['shift_rel_res_psi_L']:.2e})")
        cc.check(wf["P_L"] > 0.9994, f"N=4 ground k={k} P_L ({wf['P_L']:.6f})")
        n4_ground.append({
            "k": k, "u_star": u_s, "E_star": E_s, "D_plus": dp13, "D_minus": dm13, "lag_inv": lag13, **wf,
        })

    exc_guesses = [
        (1, 1, 9.64, -5.49),
        (1, 2, 11.82, -14.48),
        (1, 3, 14.12, -26.87),
        (2, 1, 12.93, -6.18),
    ]
    n4_excited = []
    for lvl, k_idx, u_g, E_g in exc_guesses:
        r_ex = root(lambda x: np.array(shoot_n4_plucker(x[0], x[1], p_max=12.0)[:2]), [E_g, u_g], tol=1e-15)
        E_e, u_e = float(r_ex.x[0]), float(r_ex.x[1])
        dp_e, dm_e, lag_e, _ = shoot_n4_plucker(E_e, u_e, p_max=13.0)
        cc.check(abs(dp_e) < 1e-15 and abs(dm_e) < 1e-15 and abs(lag_e) < 1e-15, f"N=4 exc n={lvl},k={k_idx}")
        n4_excited.append({"level_n": lvl, "k": k_idx, "u_star": u_e, "E_star": E_e, "D_plus": dp_e, "D_minus": dm_e})

    # Sign alternation check + unitary evolution over t in [0, 2000]
    dvr4 = build_parity_momentum_dvr(N=200, P=10.5, max_power=4, hbar=1.0)
    sign_samples = []
    for u_pt in (5.0, 7.2, 9.6, 12.0, 14.0):
        ep = float(eigh(dvr4["K_even"] + dvr4["X_even"][4] - u_pt * dvr4["X_even"][2], eigvals_only=True)[0])
        eo = float(eigh(dvr4["K_odd"] + dvr4["X_odd"][4] - u_pt * dvr4["X_odd"][2], eigvals_only=True)[0])
        sign_samples.append((u_pt, eo - ep))
    cc.check(
        sign_samples[0][1] > 0 and sign_samples[1][1] < 0 and sign_samples[2][1] > 0
        and sign_samples[3][1] < 0 and sign_samples[4][1] > 0,
        "N=4 parity splitting sign alternation + - + - +",
    )

    xg = np.linspace(-6.0, 6.0, 601)
    mask_L = xg <= 0.0
    Emat_g = np.exp(1j * np.outer(xg, dvr4["p"])) * (dvr4["dp"] / math.sqrt(2.0 * math.pi))
    u1_s = n4_ground[0]["u_star"]
    evo_rows = []
    for label, u_run in (("exact", u1_s), ("minus_0.25", u1_s - 0.25), ("plus_0.25", u1_s + 0.25)):
        ee_u, ve_u = eigh(dvr4["K_even"] + dvr4["X_even"][4] - u_run * dvr4["X_even"][2])
        eo_u, vo_u = eigh(dvr4["K_odd"] + dvr4["X_odd"][4] - u_run * dvr4["X_odd"][2])
        tp_e = dvr4["Pe"] @ ve_u[:, 0]
        tp_e /= math.sqrt(float(np.sum(tp_e ** 2) * dvr4["dp"]))
        tp_o = dvr4["Po"] @ vo_u[:, 0]
        tp_o /= math.sqrt(float(np.sum(tp_o ** 2) * dvr4["dp"]))
        psi_p = np.real(Emat_g @ tp_e)
        psi_m = np.real(Emat_g @ (-1j * tp_o))
        ir = int(np.argmin(np.abs(xg - math.sqrt(u_run / 2.0))))
        if psi_p[ir] < 0.0:
            psi_p = -psi_p
        if psi_m[ir] > 0.0:
            psi_m = -psi_m
        dE_dvr = float(eo_u[0] - ee_u[0])
        ts = np.linspace(0.0, 2000.0, 201)
        pL_series = np.array([
            float(
                np.trapezoid(
                    np.abs((np.exp(-1j * ee_u[0] * t) * psi_p + np.exp(-1j * eo_u[0] * t) * psi_m)[mask_L] / math.sqrt(2.0)) ** 2,
                    xg[mask_L],
                )
                / np.trapezoid(
                    np.abs((np.exp(-1j * ee_u[0] * t) * psi_p + np.exp(-1j * eo_u[0] * t) * psi_m) / math.sqrt(2.0)) ** 2,
                    xg,
                )
            )
            for t in ts
        ])
        swing = float(pL_series.max() - pL_series.min())
        evo_rows.append({"label": label, "u": u_run, "dE": dE_dvr, "min": float(pL_series.min()), "max": float(pL_series.max()), "swing": swing})
    cc.check(evo_rows[0]["swing"] < 1e-14, f"N=4 frozen evolution swing ({evo_rows[0]['swing']:.2e})")
    cc.check(evo_rows[1]["swing"] > 0.998 and evo_rows[2]["swing"] > 0.999, "N=4 detuned full Rabi swings")

    # SU(4) periodic Toda bijection & zero-symmetry diabolical point (with |H_3^Toda| & Berry holonomy)
    ev_t4, h4_t4, s_par, h3_t4 = solve_su4_periodic_toda_cosh_basis(N_grid=120, L=8.0, M1=28, M2e=14, k_eigs=12)
    dvr4a = build_parity_momentum_dvr(N=180, P=10.5, max_power=4, hbar=1.0)
    K4a, X1a, X2a, X4a = dvr4a["K_full"], dvr4a["X_full"][1], dvr4a["X_full"][2], dvr4a["X_full"][4]
    res_asym = minimize(
        lambda x: float(np.diff(eigh(K4a + X4a - x[0] * X2a - x[1] * X1a, eigvals_only=True)[2:4])[0]),
        [9.73, 6.10],
        method="Nelder-Mead",
        options={"xatol": 1e-13, "fatol": 1e-13, "maxiter": 2000},
    )
    u_asym, h3_asym = float(res_asym.x[0]), float(res_asym.x[1])
    ev_asym = eigh(K4a + X4a - u_asym * X2a - h3_asym * X1a, eigvals_only=True)[:4]
    asym_gap = float(ev_asym[3] - ev_asym[2])
    E_asym = float(0.5 * (ev_asym[2] + ev_asym[3]))
    cc.check(asym_gap < 1e-10, f"Asymmetric diabolical gap ({asym_gap:.2e})")

    # Real-symmetric Berry-phase holonomy around (u*, h3*) in the [Pe, i*Po] basis
    U_real4 = np.hstack([dvr4a["Pe"], 1j * dvr4a["Po"]])
    K4r = np.real(U_real4.conj().T @ K4a @ U_real4)
    X1r = np.real(U_real4.conj().T @ X1a @ U_real4)
    X2r = np.real(U_real4.conj().T @ X2a @ U_real4)
    X4r = np.real(U_real4.conj().T @ X4a @ U_real4)
    rad_a, M_ang_a = 1e-4, 48
    first_va, prev_va, min_gap_a = None, None, float("inf")
    for ma in range(M_ang_a + 1):
        th = 2.0 * math.pi * ma / M_ang_a
        eva, veca = eigh(K4r + X4r - (u_asym + rad_a * math.cos(th)) * X2r - (h3_asym + rad_a * math.sin(th)) * X1r)
        min_gap_a = min(min_gap_a, float(eva[3] - eva[2]))
        va = veca[:, 2]
        if prev_va is None:
            first_va, prev_va = va.copy(), va
        else:
            if float(np.dot(prev_va, va)) < 0.0:
                va = -va
            prev_va = va
    hol_asym = float(np.dot(first_va, prev_va))
    cc.check(abs(hol_asym - (-1.0)) < 1e-6 and min_gap_a > 5e-6, f"N=4 asym diabolical Berry holonomy ({hol_asym:+.6f})")

    lookup = [(f"sym_n0_k{r['k']}", r["u_star"], r["E_star"]) for r in n4_ground]
    lookup += [(f"sym_n{r['level_n']}_k{r['k']}", r["u_star"], r["E_star"]) for r in n4_excited]
    lookup.append(("asym_m3", u_asym, E_asym))
    sym_matched = 0
    toda4_rows = []
    for m in range(12):
        h2v = float(ev_t4[m])
        h4v, _ = h4_t4[m]
        h3v = float(h3_t4[m])
        best = min(lookup, key=lambda it: abs(h2v - it[1]))
        du = abs(h2v - best[1])
        dE = abs(h4v + best[2])
        is_m = du < 1e-4
        if is_m and best[0].startswith("sym_"):
            sym_matched += 1
            cc.check(h3v < 5e-3, f"SU(4) Toda symmetric state m={m} |H_3|={h3v:.3e} ~ 0")
        toda4_rows.append({
            "m": m, "H2": h2v, "H4": h4v, "H3_mag": h3v, "S": float(s_par[m]),
            "cls": best[0] if is_m else "asym_doublet", "du": du if is_m else None, "dE": dE if is_m else None,
        })
    cc.check(sym_matched == 8, f"SU(4) Toda symmetric bijection ({sym_matched}/8)")
    cc.check(toda4_rows[0]["du"] < 5e-13 and toda4_rows[0]["dE"] < 5e-13, "SU(4) Toda ground 13-digit match")
    cc.check(toda4_rows[3]["du"] < 1e-9 and toda4_rows[3]["dE"] < 1e-9, "SU(4) Toda m=3 diabolical match")
    cc.check(abs(toda4_rows[3]["H3_mag"] - h3_asym) < 1e-8, f"SU(4) Toda m=3 |H_3| vs h_3* ({abs(toda4_rows[3]['H3_mag'] - h3_asym):.2e})")

    results["N4"] = {
        "ground": n4_ground,
        "excited": n4_excited,
        "sign_samples": sign_samples,
        "evolution": evo_rows,
        "toda4": toda4_rows,
        "asym": {"u": u_asym, "h3": h3_asym, "E": E_asym, "gap": asym_gap, "holonomy": hol_asym, "min_ring_gap": min_gap_a},
    }

    # -------------------------------------------------------------------------
    # C. Section IV: N=3 cubic/SU(3) Toda, N=5 BICs, N=6 threefold degeneracies
    # -------------------------------------------------------------------------
    dvr3 = build_parity_momentum_dvr(N=160, P=10.0, max_power=3, hbar=1.0)
    h3_stars = []
    for th in (0.12, 0.16):
        Kt = np.diag(2.0 * np.cosh(np.exp(-1j * th) * dvr3["p"]))
        X3t = np.exp(3j * th) * dvr3["X_full"][3]
        X1t = np.exp(1j * th) * dvr3["X_full"][1]

        def _e0_cubic(hv: float) -> complex:
            ev = eigvals(Kt + X3t - hv * X1t)
            cands = [z for z in ev if z.imag <= 1e-4 and abs(z.imag) < 1.5 and -5.0 < z.real < 4.0]
            return complex(min(cands, key=lambda z: z.real))

        hs = float(brentq(lambda hv: _e0_cubic(hv).real, 4.80, 4.88, xtol=1e-14))
        zs = _e0_cubic(hs)
        cc.check(abs(zs.real) < 1e-11 and abs(zs.imag) < 1e-11, f"N=3 cubic bound state theta={th}")
        h3_stars.append((hs, zs))
    cc.check(abs(h3_stars[0][0] - h3_stars[1][0]) < 1e-12, "N=3 cubic theta invariance")
    toda3_E0 = solve_su3_periodic_toda_ground_state(N_y=44, N_z=44, L=8.0)
    toda3_diff = abs(h3_stars[0][0] - toda3_E0)
    cc.check(toda3_diff < 5e-12, f"N=3 cubic vs SU(3) Toda ({toda3_diff:.2e})")

    # N=5 unbounded quintic: 3 exact 2-fold real BICs at E=0
    n5_states = []
    for label, guess in [
        ("SU5_ground", [8.27, 12.50]),
        ("BIC_2", [10.81, 15.06]),
        ("BIC_3", [12.32, 32.87]),
    ]:
        def _res_n5(x):
            D = shoot_n5_subspace(0.0, float(x[0]), float(x[1]), p_max=12.0, n_steps=48)[0]
            return np.concatenate([D.real.ravel(), D.imag.ravel()])

        s12 = least_squares(
            _res_n5,
            guess,
            method="lm",
            xtol=1e-14,
            ftol=1e-15,
            gtol=1e-15,
            diff_step=1e-7,
        )
        D13, sv13 = shoot_n5_subspace(0.0, float(s12.x[0]), float(s12.x[1]), p_max=13.0, n_steps=52)
        pdiff = float(np.linalg.norm(D13))
        cc.check(pdiff < 1e-13 and abs(1.0 - float(sv13[0])) < 1e-14 and abs(1.0 - float(sv13[1])) < 1e-14, f"N=5 {label}")
        n5_states.append({
            "label": label, "u3": float(s12.x[0]), "u1": float(s12.x[1]),
            "proj_diff": pdiff, "cos_err": (abs(1.0 - float(sv13[0])), abs(1.0 - float(sv13[1]))),
        })

    # Complex-dilated DVR cross-check for all 3 N=5 real bound states
    dvr5 = build_parity_momentum_dvr(N=160, P=9.5, max_power=5, hbar=1.0)
    for idx_n5, st5 in enumerate(n5_states):
        u3g, u1g = st5["u3"], st5["u1"]
        e0_tol = 1e-9 if idx_n5 == 0 else 2e-9
        e1_tol = 2e-5 if idx_n5 == 0 else 5e-4
        for th in (0.08, 0.11):
            H5 = (
                np.diag(2.0 * np.cosh(np.exp(-1j * th) * dvr5["p"]))
                + np.exp(5j * th) * dvr5["X_full"][5]
                - u3g * np.exp(3j * th) * dvr5["X_full"][3]
                + u1g * np.exp(1j * th) * dvr5["X_full"][1]
            )
            ev5 = sorted(eigvals(H5), key=lambda z: abs(z))[:3]
            cc.check(abs(ev5[0]) < e0_tol and abs(ev5[1]) < e1_tol and abs(ev5[2]) > 7.2,
                     f"N=5 {st5['label']} dilated DVR theta={th}")

    # N=6 symmetric sextic: 2 exact 3-fold degeneracies + Berry holonomy + 3-well localization
    dvr6 = build_parity_momentum_dvr(N=180, P=9.5, max_power=6, hbar=1.0)
    Ke6, X2e6, X4e6, X6e6 = dvr6["K_even"], dvr6["X_even"][2], dvr6["X_even"][4], dvr6["X_even"][6]
    Ko6, X2o6, X4o6, X6o6 = dvr6["K_odd"], dvr6["X_odd"][2], dvr6["X_odd"][4], dvr6["X_odd"][6]

    n6_triples = []
    for label, guess in [
        ("SU6_ground_3fold", [7.29, 9.96, 23.19]),
        ("SU6_second_3fold", [10.30, 13.63, 44.61]),
    ]:
        s12 = least_squares(
            lambda x: shoot_n6_subspace(float(x[0]), float(x[1]), float(x[2]), p_max=12.0, n_steps=48)[0].ravel(),
            guess,
            method="lm",
            xtol=1e-14,
            ftol=1e-15,
            gtol=1e-15,
            diff_step=1e-7,
        )
        E_s, u4_s, u2_s = float(s12.x[0]), float(s12.x[1]), float(s12.x[2])
        B13, se13, so13, lag13 = shoot_n6_subspace(E_s, u4_s, u2_s, p_max=13.0, n_steps=52)
        bnorm = float(np.linalg.norm(B13))
        cc.check(bnorm < 1e-13 and lag13 < 1e-13, f"N=6 {label} ||B||={bnorm:.2e}")
        cc.check(float(se13[1]) < 1e-13 and float(se13[2]) < 1e-13 and float(so13[2]) < 1e-13, f"N=6 {label} SVs")

        # Even-sector Berry-phase holonomy around circle r = 1e-4
        rad = 1e-4
        M_ang = 48
        first_v, prev_v = None, None
        min_gap = float("inf")
        for m in range(M_ang + 1):
            th = 2.0 * math.pi * m / M_ang
            ev, vec = eigh(Ke6 + X6e6 - (u4_s + rad * math.cos(th)) * X4e6 + (u2_s + rad * math.sin(th)) * X2e6)
            min_gap = min(min_gap, float(ev[1] - ev[0]))
            v = vec[:, 0]
            if prev_v is None:
                first_v, prev_v = v.copy(), v
            else:
                if float(np.dot(prev_v, v)) < 0.0:
                    v = -v
                prev_v = v
        hol = float(np.dot(first_v, prev_v))
        cc.check(abs(hol - (-1.0)) < 1e-6, f"N=6 {label} Berry holonomy ({hol:.6f})")
        ee_pt = eigh(Ke6 + X6e6 - u4_s * X4e6 + u2_s * X2e6, eigvals_only=True)
        eo_pt = eigh(Ko6 + X6o6 - u4_s * X4o6 + u2_s * X2o6, eigvals_only=True)
        dvr6_err = max(abs(float(ee_pt[0]) - E_s), abs(float(ee_pt[1]) - E_s), abs(float(eo_pt[0]) - E_s))
        cc.check(dvr6_err < 1e-5, f"N=6 {label} independent DVR 3-fold err ({dvr6_err:.2e})")
        n6_triples.append({
            "label": label, "E_star": E_s, "u4_star": u4_s, "u2_star": u2_s,
            "B_norm": bnorm, "s_even": [float(v) for v in se13], "s_odd": [float(v) for v in so13],
            "lag_err": lag13, "holonomy": hol, "min_ring_gap": min_gap,
        })

    # Three-well stationary localization at Triple Point #1 (exact cut-point integration: sum == 1)
    u4_1, u2_1 = n6_triples[0]["u4_star"], n6_triples[0]["u2_star"]
    _, ve6 = eigh(Ke6 + X6e6 - u4_1 * X4e6 + u2_1 * X2e6)
    _, vo6 = eigh(Ko6 + X6o6 - u4_1 * X4o6 + u2_1 * X2o6)
    xg6 = np.linspace(-4.5, 4.5, 901)
    Emat6 = np.exp(1j * np.outer(xg6, dvr6["p"])) * (dvr6["dp"] / math.sqrt(2.0 * math.pi))

    def _to_x6(tp: np.ndarray, is_odd: bool) -> np.ndarray:
        tp = tp / math.sqrt(float(np.sum(np.abs(tp) ** 2) * dvr6["dp"]))
        return np.real(Emat6 @ ((-1j * tp) if is_odd else tp))

    phi_e0 = _to_x6(dvr6["Pe"] @ ve6[:, 0], False)
    phi_e1 = _to_x6(dvr6["Pe"] @ ve6[:, 1], False)
    phi_o0 = _to_x6(dvr6["Po"] @ vo6[:, 0], True)
    disc6 = 4.0 * u4_1 ** 2 - 12.0 * u2_1
    x_bar = math.sqrt((2.0 * u4_1 - math.sqrt(disc6)) / 6.0)
    x_side = math.sqrt((2.0 * u4_1 + math.sqrt(disc6)) / 6.0)
    W_C = np.array([
        [int_interval(xg6, phi_e0 ** 2, -x_bar, x_bar), int_interval(xg6, phi_e0 * phi_e1, -x_bar, x_bar)],
        [int_interval(xg6, phi_e1 * phi_e0, -x_bar, x_bar), int_interval(xg6, phi_e1 ** 2, -x_bar, x_bar)],
    ])
    _, wv = eigh(W_C)
    psi_C = wv[0, 1] * phi_e0 + wv[1, 1] * phi_e1
    psi_Se = wv[0, 0] * phi_e0 + wv[1, 0] * phi_e1
    idx_s = int(np.argmin(np.abs(xg6 - x_side)))
    if psi_Se[idx_s] < 0.0:
        psi_Se = -psi_Se
    if phi_o0[idx_s] > 0.0:
        phi_o0 = -phi_o0
    psi_L6 = (psi_Se + phi_o0) / math.sqrt(2.0)
    psi_R6 = (psi_Se - phi_o0) / math.sqrt(2.0)

    pC = tuple(split_interval_probs(xg6, psi_C ** 2, (-x_bar, x_bar)))
    pL = tuple(split_interval_probs(xg6, psi_L6 ** 2, (-x_bar, x_bar)))
    pR = tuple(split_interval_probs(xg6, psi_R6 ** 2, (-x_bar, x_bar)))
    cc.check(pC[1] > 0.9960 and pL[0] > 0.9882 and pR[2] > 0.9882, "N=6 triple-well localization")
    cc.check(abs(sum(pC) - 1.0) < 1e-14 and abs(sum(pL) - 1.0) < 1e-14 and abs(sum(pR) - 1.0) < 1e-14, "N=6 triple-well probability partition == 1")

    # N=8 symmetric octic: exact fourfold ground-state degeneracy E_0(+) = E_0(-) = E_1(+) = E_1(-)
    sol_n8 = least_squares(
        lambda x: shoot_n8_subspace(float(x[0]), float(x[1]), float(x[2]), float(x[3]), p_max=13.5, n_steps=68)[0].ravel(),
        [-11.24, 13.34, 53.15, 64.09],
        method="lm",
        xtol=1e-14,
        ftol=1e-15,
        gtol=1e-15,
        diff_step=1e-7,
        max_nfev=60,
    )
    E8_s, u6_8, u4_8, u2_8 = [float(v) for v in sol_n8.x]
    B8_145, se8_145, so8_145, lag8_145 = shoot_n8_subspace(E8_s, u6_8, u4_8, u2_8, p_max=14.5, n_steps=76)
    b8_norm = float(np.linalg.norm(B8_145))
    cc.check(b8_norm < 1e-10 and lag8_145 < 1e-13, f"N=8 4-fold ||B||={b8_norm:.2e}, lag={lag8_145:.2e}")
    cc.check(float(se8_145[2]) < 1e-10 and float(so8_145[2]) < 1e-10, "N=8 4-fold 2-even + 2-odd null SVs")

    # Independent Hermite-basis verification of N=8 fourfold degeneracy, dual-sector Berry holonomies & 4-well Wannier states
    M8_h, om8_h = 100, 1.8
    K8_h, _ = build_hermite_position_ops(M8_h, hbar=1.0, omega=om8_h)
    K8_h = np.real(K8_h)
    _, X8_big = build_hermite_position_ops(M8_h + 12, hbar=1.0, omega=om8_h)
    X8_big = np.real(X8_big)
    X8_2f = X8_big @ X8_big
    X8_4f = X8_2f @ X8_2f
    X8_6f = X8_4f @ X8_2f
    X8_8f = X8_4f @ X8_4f
    X8_2, X8_4, X8_6, X8_8 = X8_2f[:M8_h, :M8_h], X8_4f[:M8_h, :M8_h], X8_6f[:M8_h, :M8_h], X8_8f[:M8_h, :M8_h]
    H8_h = K8_h + X8_8 - u6_8 * X8_6 + u4_8 * X8_4 - u2_8 * X8_2
    ee8_h, ve8_h = eigh(H8_h[0::2, 0::2])
    eo8_h, vo8_h = eigh(H8_h[1::2, 1::2])
    n8_herm_spread = float(max(ee8_h[1], eo8_h[1]) - min(ee8_h[0], eo8_h[0]))
    n8_herm_err = float(max(abs(ee8_h[0] - E8_s), abs(ee8_h[1] - E8_s), abs(eo8_h[0] - E8_s), abs(eo8_h[1] - E8_s)))
    cc.check(n8_herm_spread < 5e-8 and n8_herm_err < 5e-8, f"N=8 Hermite 4-fold spread={n8_herm_spread:.2e}")

    # Dual-sector Berry holonomies around (u4*, u2*) at fixed u6 = u6* (r = 1e-3)
    rad8, M_ang8 = 1e-3, 48
    hol8_map: Dict[str, Tuple[float, float]] = {}
    for sec_name, sl in (("even", slice(0, None, 2)), ("odd", slice(1, None, 2))):
        Ks, X2s, X4s, X6s, X8s = K8_h[sl, sl], X8_2[sl, sl], X8_4[sl, sl], X8_6[sl, sl], X8_8[sl, sl]
        first_v8, prev_v8, min_g8 = None, None, float("inf")
        for m8 in range(M_ang8 + 1):
            th = 2.0 * math.pi * m8 / M_ang8
            ev8, vec8 = eigh(Ks + X8s - u6_8 * X6s + (u4_8 + rad8 * math.cos(th)) * X4s - (u2_8 + rad8 * math.sin(th)) * X2s)
            min_g8 = min(min_g8, float(ev8[1] - ev8[0]))
            v8 = vec8[:, 0]
            if prev_v8 is None:
                first_v8, prev_v8 = v8.copy(), v8
            else:
                if float(np.dot(prev_v8, v8)) < 0.0:
                    v8 = -v8
                prev_v8 = v8
        hol8_val = float(np.dot(first_v8, prev_v8))
        cc.check(abs(hol8_val - (-1.0)) < 1e-6 and min_g8 > 5e-4, f"N=8 {sec_name} Berry holonomy ({hol8_val:+.6f})")
        hol8_map[sec_name] = (hol8_val, min_g8)

    # 4-well stationary Wannier localization in Hermite basis with exact cut points (-x_bar_out, 0, +x_bar_out)
    xg8 = np.linspace(-4.0, 4.0, 1601)
    u8_sc = math.sqrt(om8_h) * xg8
    phi8 = np.zeros((M8_h, len(xg8)), dtype=np.float64)
    phi8[0] = (om8_h / math.pi) ** 0.25 * np.exp(-0.5 * u8_sc * u8_sc)
    phi8[1] = math.sqrt(2.0) * u8_sc * phi8[0]
    for n8 in range(1, M8_h - 1):
        phi8[n8 + 1] = math.sqrt(2.0 / (n8 + 1.0)) * u8_sc * phi8[n8] - math.sqrt(n8 / (n8 + 1.0)) * phi8[n8 - 1]
    basis4_n8 = [ve8_h[:, 0] @ phi8[0::2], ve8_h[:, 1] @ phi8[0::2], vo8_h[:, 0] @ phi8[1::2], vo8_h[:, 1] @ phi8[1::2]]
    V4_n8 = np.zeros((M8_h, 4))
    V4_n8[0::2, 0] = ve8_h[:, 0]
    V4_n8[0::2, 1] = ve8_h[:, 1]
    V4_n8[1::2, 2] = vo8_h[:, 0]
    V4_n8[1::2, 3] = vo8_h[:, 1]
    x_centers_n8, W_loc_n8 = eigh(V4_n8.T @ X8_big[:M8_h, :M8_h] @ V4_n8)
    b_roots_n8 = sorted(r.real for r in np.roots([4.0, -3.0 * u6_8, 2.0 * u4_8, -u2_8]) if abs(r.imag) < 1e-8 and r.real > 0)
    x_bar_out_n8 = math.sqrt(b_roots_n8[1])
    n8_well_probs_full = []
    n8_well_diag = []
    for wi in range(4):
        psi_w = sum(W_loc_n8[a, wi] * basis4_n8[a] for a in range(4))
        ps_w = split_interval_probs(xg8, psi_w ** 2, (-x_bar_out_n8, 0.0, x_bar_out_n8))
        cc.check(abs(sum(ps_w) - 1.0) < 1e-14, f"N=8 Wannier #{wi+1} probability partition == 1")
        n8_well_probs_full.append(ps_w)
        n8_well_diag.append(ps_w[wi])
    cc.check(min(n8_well_diag) > 0.949 and max(n8_well_diag) > 0.986, f"N=8 4-well localization {n8_well_diag}")

    results["N3_N5_N6_N8"] = {
        "N3": {"h_star": h3_stars[0][0], "toda3": toda3_E0, "diff": toda3_diff},
        "N5": n5_states,
        "N6_triples": n6_triples,
        "N6_loc": {"x_bar": x_bar, "x_side": x_side, "psi_C": pC, "psi_L": pL, "psi_R": pR},
        "N8": {
            "E_star": E8_s, "u6_star": u6_8, "u4_star": u4_8, "u2_star": u2_8,
            "B_norm": b8_norm, "lag_err": lag8_145,
            "s_even": [float(v) for v in se8_145], "s_odd": [float(v) for v in so8_145],
            "hermite_spread": n8_herm_spread, "hermite_err": n8_herm_err,
            "berry_even": hol8_map["even"], "berry_odd": hol8_map["odd"],
            "x_bar_out": x_bar_out_n8, "centers": [float(c) for c in x_centers_n8],
            "well_probs_diag": n8_well_diag, "well_probs_full": n8_well_probs_full,
        },
    }

    # -------------------------------------------------------------------------
    # D. Section V: Pure-ODE O(hbar^2) WKB, Borel Flip & Chebyshev Action Laws
    # -------------------------------------------------------------------------
    dvr_cal = build_parity_momentum_dvr(N=140, P=12.0, max_power=2, hbar=0.1)
    E0_cal = float(eigh(dvr_cal["K_even"] + dvr_cal["X_even"][2], eigvals_only=True)[0])
    I0_cal = 2.0 * quad(lambda x: math.acosh(0.5 * (E0_cal - x * x)), -math.sqrt(E0_cal - 2.0), math.sqrt(E0_cal - 2.0), epsabs=1e-12, epsrel=1e-12)[0]
    def _h2_G(ev: float) -> float:
        xt = math.sqrt(ev - 2.0)
        return 2.0 * quad(lambda x: 2.0 * math.sqrt(max(0.0, (0.5 * (ev - x * x)) ** 2 - 1.0)), -xt, xt, epsabs=1e-12, epsrel=1e-12)[0]
    cal_coeff = (math.pi * 0.1 - I0_cal) / (0.01 * d2_dE2(_h2_G, E0_cal, h=1e-3))
    cc.check(abs(cal_coeff - (-1.0 / 12.0)) < 1e-5, f"H2 O(hbar^2) -1/12 calibration ({cal_coeff:.8f})")

    wkb_rows = []
    for kind, lst in (("ground", n4_ground), ("excited_n1", [r for r in n4_excited if r["level_n"] == 1])):
        for r in lst:
            phi0, phi2 = dw_phi0_and_phi2(r["u_star"], r["E_star"])
            tgt = r["k"] - 0.5
            err0 = abs(phi0 / math.pi - tgt)
            err2 = abs((phi0 + phi2) / math.pi - tgt)
            gain = err0 / err2
            cc.check(err2 < err0 and gain > 4.0, f"WKB O(hbar^2) {kind} k={r['k']} gain={gain:.1f}x")
            wkb_rows.append((kind, r["k"], tgt, phi0 / math.pi, (phi0 + phi2) / math.pi, err0, err2, gain))

    # Borel dominance flip across u = 2, 4, u*_1 and resummation at u*_1
    borel_rows = []
    for u_val in (2.0, 4.0, u1_s):
        aser = h4_double_well_pert_series(u_val, K_hbar=18, dps=50)
        binfo = detect_borel_singularity(aser, dps=40)
        two_sb, neg_sl = dw_classical_actions(u_val)
        borel_rows.append((u_val, binfo["mode"], float(mp.re(binfo["S_lead_pade"])) if binfo["S_lead_pade"] is not None else None, two_sb, neg_sl, binfo["direct_poles"][:3]))
    cc.check(abs(borel_rows[0][2] - 2.74337) < 1e-3, "Borel flip u=2 positive bion pole")
    cc.check(borel_rows[1][1] == "inconclusive", "Borel flip u=4 collision inconclusive")
    cc.check(abs(borel_rows[2][2] - (-4.56181)) < 1e-3, "Borel flip u*_1 negative loop pole")

    a_u1 = h4_double_well_pert_series(u1_s, K_hbar=20, dps=55)
    cbp_u1, _ = conformal_borel_resum_standalone(a_u1[:19], mp.mpf("1.0"), S_real=None, dps=35)
    e_cl_u1 = 2.0 - 0.25 * u1_s * u1_s
    raw_err_u1 = abs(float(e_cl_u1 + sum(a_u1[:19])) - n4_ground[0]["E_star"])
    res_u1 = n4_ground[0]["E_star"] - float(e_cl_u1 + cbp_u1)
    gain_u1 = raw_err_u1 / abs(res_u1)
    cc.check(gain_u1 > 1.3e9 and -3e-5 < res_u1 < -2e-5, f"Borel resummation gain={gain_u1:.2e}, res={res_u1:.3e}")

    # Borel-Pade order convergence across K = 14, 16, 18, 20 with exact S_real = -S_loop(u*_1)
    _, neg_sl_u1 = dw_classical_actions(u1_s)
    assert neg_sl_u1 is not None
    borel_conv = []
    for K_ord in (14, 16, 18, 20):
        cbp_k, _ = conformal_borel_resum_standalone(a_u1[: K_ord + 1], mp.mpf("1.0"), S_real=mp.mpf(neg_sl_u1), dps=35)
        e_k = float(e_cl_u1 + cbp_k)
        borel_conv.append((K_ord, e_k, n4_ground[0]["E_star"] - e_k))
    cc.check(abs(borel_conv[0][2]) < 2e-4 and abs(borel_conv[1][2]) < 6e-5 and abs(borel_conv[2][2]) < 3e-5 and abs(borel_conv[3][2]) < 2e-6, "Borel-Pade K=14..20 convergence")

    # Universal 4N Chebyshev collision action conservation laws: N=4 (16), N=6 (24), N=8 (32)
    b4, l4 = dw_classical_actions(4.0)
    cc.check(abs(b4.real - 16.0 * (2.0 - math.sqrt(2.0))) < 1e-13, "N=4 u=4 S_bion = 2*S_inst")
    cc.check(abs((-l4) - 16.0 * (math.sqrt(2.0) - 1.0)) < 1e-13, "N=4 u=4 S_loop")
    cc.check(abs((b4.real + (-l4)) - 16.0) < 1e-13, "N=4 u=4 conservation == 16 = 4*4")

    n6_si, _ = quad(lambda a: 2.0 * (2.0 * math.cos(math.pi / 6.0 + a / 3.0) - 2.0 * math.sin(a / 3.0)), 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13)
    n6_so, _ = quad(lambda a: 4.0 * (2.0 * math.cos(math.pi / 6.0 - a / 3.0) - 2.0 * math.cos(math.pi / 6.0 + a / 3.0)), 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13)
    n6_sc, _ = quad(lambda a: 4.0 * (4.0 * math.sin(a / 3.0)), 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13)
    cc.check(abs(n6_si - 6.0 * (2.0 * math.sqrt(3.0) - 3.0)) < 1e-13, "N=6 S_inst")
    cc.check(abs(n6_so - 12.0 * (2.0 - math.sqrt(3.0))) < 1e-13, "N=6 S_loop_outer")
    cc.check(abs(n6_sc - 24.0 * (2.0 - math.sqrt(3.0))) < 1e-13, "N=6 S_loop_center")
    cc.check(abs((n6_si + n6_so) - 6.0) < 1e-13, "N=6 law 1 == 6")
    cc.check(abs((2.0 * n6_si + n6_sc) - 12.0) < 1e-13, "N=6 law 2 == 12")
    cc.check(abs((4.0 * n6_si + 2.0 * n6_so + n6_sc) - 24.0) < 1e-13, "N=6 law 3 == 24 = 4*6")

    # N=8 Chebyshev threshold V_8(x) = (2 T_4(x/2))^2 = (x^4 - 4x^2 + 2)^2: 40-dps quadrature + PSLQ
    with mp.workdps(42):
        s8_ic = mp.quad(lambda a: 4 * (2 * mp.cos(3 * mp.pi / 8 + a / 4)), [0, mp.pi / 2])
        s8_io = mp.quad(lambda a: 2 * (2 * mp.cos(mp.pi / 8 + a / 4) - 2 * mp.cos(3 * mp.pi / 8 - a / 4)), [0, mp.pi / 2])
        s8_li = mp.quad(lambda a: 4 * (2 * mp.cos(3 * mp.pi / 8 - a / 4) - 2 * mp.cos(3 * mp.pi / 8 + a / 4)), [0, mp.pi / 2])
        s8_lo = mp.quad(lambda a: 4 * (2 * mp.cos(mp.pi / 8 - a / 4) - 2 * mp.cos(mp.pi / 8 + a / 4)), [0, mp.pi / 2])
        c8_mp, s8_mp, r2_mp = mp.cos(mp.pi / 8), mp.sin(mp.pi / 8), mp.sqrt(2)
        cc.check(abs(s8_ic - 32 * (1 - c8_mp)) < mp.mpf("1e-38"), "N=8 S_inst_center closed form")
        cc.check(abs(s8_io - 16 * (r2_mp - s8_mp - c8_mp)) < mp.mpf("1e-38"), "N=8 S_inst_outer closed form")
        cc.check(abs(s8_li - 16 * (4 * c8_mp - 2 - r2_mp)) < mp.mpf("1e-38"), "N=8 S_loop_inner closed form")
        cc.check(abs(s8_lo - 16 * (4 * s8_mp - r2_mp)) < mp.mpf("1e-38"), "N=8 S_loop_outer closed form")
        rel_n8 = mp.pslq([s8_ic, s8_io, s8_li, s8_lo, mp.mpf(1)], tol=mp.mpf("1e-34"), maxcoeff=1000)
        assert rel_n8 is not None
        if rel_n8[0] < 0:
            rel_n8 = [-x for x in rel_n8]
        cc.check(rel_n8 == [4, 4, 3, 1, -32], f"N=8 PSLQ unique rational law == 32 ({rel_n8})")
        rel_n8_q2 = mp.pslq([s8_ic, s8_li, mp.mpf(1), r2_mp], tol=mp.mpf("1e-34"), maxcoeff=1000)
        assert rel_n8_q2 is not None
        if rel_n8_q2[0] < 0:
            rel_n8_q2 = [-x for x in rel_n8_q2]
        cc.check(rel_n8_q2 == [2, 1, -32, 16], f"N=8 PSLQ Q(sqrt 2) sub-law ({rel_n8_q2})")
        n8_actions = (float(s8_ic), float(s8_io), float(s8_li), float(s8_lo))

    results["WKB_Borel_Actions"] = {
        "cal_coeff": cal_coeff,
        "wkb_rows": wkb_rows,
        "borel_rows": borel_rows,
        "u1_resum": {"raw_err": raw_err_u1, "residual": res_u1, "gain": gain_u1, "conv": borel_conv},
        "N4_u4": (b4.real, -l4),
        "N6_69": (n6_si, n6_so, n6_sc),
        "N8_cheb": n8_actions,
    }

    dt = time.perf_counter() - t_start
    results["summary"] = {"checks_passed": cc.passed, "wall_sec": dt}
    return results


def main() -> None:
    res = run_all_verifications()
    s = res["summary"]
    print("=" * 84)
    print(f"VERIFICATION PASS: {s['checks_passed']} checks passed in {s['wall_sec']:.2f} s (0 warnings)")
    print("=" * 84)
    print(f"[Sec II]  N=2 dual-basis err={res['N2']['basis_err']:.2e}, min parity gap={res['N2']['min_gap']:.6f}, S_lead={res['N2']['S_lead']:.4f}")
    g1 = res["N4"]["ground"]
    print(f"[Sec III] N=4 crossings: u*={[round(r['u_star'], 6) for r in g1]}")
    shift_strs = [f"{r['shift_rel_res_psi_L']:.2e}" for r in g1]
    print(f"          P_L={[round(r['P_L'], 6) for r in g1]}, shift_res={shift_strs}")
    ev = res["N4"]["evolution"]
    print(f"          Unitary t in [0,2000]: exact swing={ev[0]['swing']:.2e} vs detuned ({ev[1]['swing']:.4f}, {ev[2]['swing']:.4f})")
    t0 = res["N4"]["toda4"][0]
    as_pt = res["N4"]["asym"]
    print(f"          SU(4) Toda 8/8 matched (ground dH2={t0['du']:.2e}, dH4={t0['dE']:.2e}); asym diabolical u*={as_pt['u']:.6f}, h3*={as_pt['h3']:.6f}, gap={as_pt['gap']:.2e}, Berry={as_pt['holonomy']:+.6f}")
    n3 = res["N3_N5_N6_N8"]["N3"]
    n5 = res["N3_N5_N6_N8"]["N5"][0]
    n6_0, n6_1 = res["N3_N5_N6_N8"]["N6_triples"]
    n6_l = res["N3_N5_N6_N8"]["N6_loc"]
    n8 = res["N3_N5_N6_N8"]["N8"]
    print(f"[Sec IV]  N=3 cubic vs SU(3) Toda: h*={n3['h_star']:.12f} (diff={n3['diff']:.2e})")
    print(f"          N=5 BIC #1: u3*={n5['u3']:.9f}, u1*={n5['u1']:.9f} (||Pi+-Pi-||={n5['proj_diff']:.2e})")
    print(f"          N=6 3-fold #1: ({n6_0['u4_star']:.9f}, {n6_0['u2_star']:.9f}, E*={n6_0['E_star']:.9f}) ||B||={n6_0['B_norm']:.2e} Berry={n6_0['holonomy']:+.6f}")
    print(f"          N=6 3-fold #2: ({n6_1['u4_star']:.9f}, {n6_1['u2_star']:.9f}, E*={n6_1['E_star']:.9f}) ||B||={n6_1['B_norm']:.2e} Berry={n6_1['holonomy']:+.6f}")
    print(f"          N=6 3-well loc: P_C={n6_l['psi_C'][1]:.6f}, P_L={n6_l['psi_L'][0]:.6f}, P_R={n6_l['psi_R'][2]:.6f} (sum=1)")
    print(f"          N=8 4-fold: (u6*={n8['u6_star']:.9f}, u4*={n8['u4_star']:.9f}, u2*={n8['u2_star']:.9f}, E*={n8['E_star']:.9f}) ||B||={n8['B_norm']:.2e}, Hermite spread={n8['hermite_spread']:.2e}, Berry=({n8['berry_even'][0]:+.4f},{n8['berry_odd'][0]:+.4f})")
    print(f"          N=8 4-well loc: {[round(100*p, 2) for p in n8['well_probs_diag']]}%")
    wb = res["WKB_Borel_Actions"]
    print(f"[Sec V]   H2 calib={wb['cal_coeff']:.8f} vs -1/12; u*_1 Borel gain={wb['u1_resum']['gain']:.2e} (res={wb['u1_resum']['residual']:.3e})")
    print(f"          Universal 4N Chebyshev sums: N=4 -> {sum(wb['N4_u4']):.12f}, N=6 -> {4*wb['N6_69'][0]+2*wb['N6_69'][1]+wb['N6_69'][2]:.12f}, N=8 -> {4*wb['N8_cheb'][0]+4*wb['N8_cheb'][1]+3*wb['N8_cheb'][2]+wb['N8_cheb'][3]:.12f}")


if __name__ == "__main__":
    main()
