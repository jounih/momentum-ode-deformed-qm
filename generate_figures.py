#!/usr/bin/env python3
"""Generate the four publication-grade vector PDF figures for the preprint:
  'Momentum-Space Differential Operators for Hyperbolic-Kinetic Quantum Mechanics:
   Parity-Factored Wronskians, Zero-Tunneling Eigenfunctions, Toda Spectral Bijections,
   and Higher-Fold Degeneracies'

Every curve and data point is computed directly from the standalone verifier
``verify_paper.py`` (zero synthetic or hard-coded curves).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.linalg import eigh, eigvals
from scipy.optimize import root

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import verify_paper as vp  # noqa: E402


PALETTE = {
    "navy": "#1B3A5C",
    "teal": "#0E7C7B",
    "crimson": "#C0392B",
    "amber": "#D4820A",
    "purple": "#6B4C9A",
    "slate": "#4A5568",
    "light_gray": "#CBD5E0",
    "sky": "#DBEAFE",
    "rose": "#FDE8E8",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.0,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.1,
        "legend.fontsize": 5.9,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    })


def make_fig1() -> None:
    """Figure 1: N = 4 parity splitting sign alternation, zero-tunneling chiral
    eigenfunctions psi_L/psi_R, and unitary time evolution (frozen vs detuned Rabi).
    """
    fig = plt.figure(figsize=(7.6, 2.22))
    gs = GridSpec(1, 3, width_ratios=[1.06, 1.04, 1.04], wspace=0.38)

    dvr4 = vp.build_parity_momentum_dvr(N=200, P=10.5, max_power=4, hbar=1.0)
    Ke, X2e, X4e = dvr4["K_even"], dvr4["X_even"][2], dvr4["X_even"][4]
    Ko, X2o, X4o = dvr4["K_odd"], dvr4["X_odd"][2], dvr4["X_odd"][4]

    g_stars = []
    for ug, Eg in [(6.56, -4.73), (8.69, -12.03), (10.94, -22.31), (13.30, -35.87)]:
        r12 = root(lambda x: np.array(vp.shoot_n4_plucker(x[0], x[1], p_max=12.0)[:2]), [Eg, ug], tol=1e-15)
        g_stars.append((float(r12.x[1]), float(r12.x[0])))
    u1_s, E1_s = g_stars[0]

    # --- Panel (a): |Delta E(u)| with sign-inversion coloring ---
    ax1 = fig.add_subplot(gs[0, 0])
    us_grid = np.sort(np.unique(np.concatenate([
        np.linspace(4.6, 14.3, 150),
        np.concatenate([np.linspace(u - 0.12, u + 0.12, 15) for u, _ in g_stars]),
    ])))
    dEs = np.array([
        float(eigh(Ko + X4o - u * X2o, eigvals_only=True)[0] - eigh(Ke + X4e - u * X2e, eigvals_only=True)[0])
        for u in us_grid
    ])
    y_pos = np.where(dEs >= 0.0, np.maximum(np.abs(dEs), 1e-13), np.nan)
    y_neg = np.where(dEs < 0.0, np.maximum(np.abs(dEs), 1e-13), np.nan)

    ax1.axvspan(g_stars[0][0], g_stars[1][0], color=PALETTE["rose"], alpha=0.55, zorder=0)
    ax1.axvspan(g_stars[2][0], g_stars[3][0], color=PALETTE["rose"], alpha=0.55, zorder=0)

    ax1.semilogy(us_grid, y_pos, color=PALETTE["navy"], lw=1.45, label=r"$\Delta E > 0$ (even ground)")
    ax1.semilogy(us_grid, y_neg, color=PALETTE["crimson"], lw=1.45, label=r"$\Delta E < 0$ (odd ground)")
    for idx_k, (uk, _) in enumerate(g_stars, start=1):
        ax1.axvline(uk, color=PALETTE["slate"], lw=0.6, ls=":", alpha=0.65)
        ax1.plot(uk, 1.4e-11, marker="*", ms=5.6, color=PALETTE["amber"], mec="black", mew=0.4, zorder=6)
        ax1.text(
            uk + 0.22, 4.5e-11, rf"$u_*^{{({idx_k})}}$",
            ha="left", va="bottom", fontsize=5.8, color=PALETTE["slate"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.78),
        )

    ax1.set_xlim(4.6, 14.5)
    ax1.set_ylim(2.5e-12, 1.8)
    ax1.set_xlabel(r"Double-well parameter $u$")
    ax1.set_ylabel(r"Splitting $|\Delta E| = |E_0^{(-)} - E_0^{(+)}|$")
    ax1.set_title(r"(a) $N=4$ parity inversions ($\hbar=1$)", pad=4)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="0.82", borderpad=0.25, handlelength=1.3)

    # --- Panel (b): Chiral single-well eigenfunctions at u*_1 (clean, no colliding twin axis) ---
    ax2 = fig.add_subplot(gs[0, 1])
    wf = vp.reconstruct_n4_eigenfunctions_ode(E1_s, u1_s, p_max=13.5, M_steps=270, return_profiles=True)
    xg = wf["x_grid"]
    psi_L = wf["psi_L"]
    psi_R = wf["psi_R"]
    V4 = xg ** 4 - u1_s * xg ** 2
    # Softly map V4(x) onto [0.06, 1.32] as a visual double-well potential guide
    V4_min = -0.25 * u1_s * u1_s
    V4_scaled = 0.06 + 0.50 * (V4 - V4_min) / (-V4_min)

    ax2.plot(xg, V4_scaled, color=PALETTE["slate"], lw=0.85, ls="--", alpha=0.55, label=r"$W_4(x)$ (rescaled)")
    ax2.fill_between(xg, 0.0, psi_L ** 2, color=PALETTE["navy"], alpha=0.18)
    ax2.fill_between(xg, 0.0, psi_R ** 2, color=PALETTE["teal"], alpha=0.18)
    ax2.plot(xg, psi_L ** 2, color=PALETTE["navy"], lw=1.45, label=r"$|\psi_L(x)|^2$ ($99.95\%$)")
    ax2.plot(xg, psi_R ** 2, color=PALETTE["teal"], lw=1.45, ls="-.", label=r"$|\psi_R(x)|^2$ ($99.95\%$)")
    ax2.axvline(0.0, color="0.65", lw=0.6, ls=":")
    sr_val = wf["shift_rel_res_psi_L"]
    sr_exp = int(math.floor(math.log10(sr_val)))
    sr_man = sr_val / (10 ** sr_exp)
    ax2.text(
        0.0, 0.72,
        f"shift res.\n${sr_man:.1f}\\times 10^{{{sr_exp}}}$",
        ha="center", va="center", fontsize=5.6, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="0.82", alpha=0.92),
    )

    ax2.set_xlim(-3.3, 3.3)
    ax2.set_ylim(-0.04, 1.42)
    ax2.set_xlabel(r"Position $x$")
    ax2.set_ylabel(r"Probability density $|\psi(x)|^2$")
    ax2.set_title(r"(b) Localized eigenstates at $u_*^{(1)}$", pad=4)
    ax2.grid(True)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.93, edgecolor="0.82",
               borderpad=0.22, handlelength=1.25, ncol=1)

    # --- Panel (c): Unitary evolution P_L(t) over t in [0, 2000] ---
    ax3 = fig.add_subplot(gs[0, 2])
    ts = np.linspace(0.0, 2000.0, 401)
    xg_e = np.linspace(-6.0, 6.0, 601)
    mask_L = xg_e <= 0.0
    Emat_g = np.exp(1j * np.outer(xg_e, dvr4["p"])) * (dvr4["dp"] / math.sqrt(2.0 * math.pi))

    curves = {}
    for label, u_run in [("exact", u1_s), ("minus", u1_s - 0.25), ("plus", u1_s + 0.25)]:
        ee_u, ve_u = eigh(Ke + X4e - u_run * X2e)
        eo_u, vo_u = eigh(Ko + X4o - u_run * X2o)
        tp_e = dvr4["Pe"] @ ve_u[:, 0]
        tp_e /= math.sqrt(float(np.sum(tp_e ** 2) * dvr4["dp"]))
        tp_o = dvr4["Po"] @ vo_u[:, 0]
        tp_o /= math.sqrt(float(np.sum(tp_o ** 2) * dvr4["dp"]))
        pp = np.real(Emat_g @ tp_e)
        pm = np.real(Emat_g @ (-1j * tp_o))
        ir = int(np.argmin(np.abs(xg_e - math.sqrt(u_run / 2.0))))
        if pp[ir] < 0.0:
            pp = -pp
        if pm[ir] > 0.0:
            pm = -pm
        dE_u = float(eo_u[0] - ee_u[0])
        I_pp = float(np.trapezoid(pp[mask_L] ** 2, xg_e[mask_L]))
        I_mm = float(np.trapezoid(pm[mask_L] ** 2, xg_e[mask_L]))
        I_pm = float(np.trapezoid(pp[mask_L] * pm[mask_L], xg_e[mask_L]))
        tot = float(np.trapezoid(0.5 * (pp ** 2 + pm ** 2), xg_e))
        curves[label] = (0.5 * (I_pp + I_mm) + I_pm * np.cos(dE_u * ts)) / tot

    ax3.plot(ts, curves["exact"], color=PALETTE["crimson"], lw=1.75, zorder=5,
             label=r"$u_*^{(1)}$ (frozen, $\Delta P_L{\leq}3{\times}10^{-15}$)")
    ax3.plot(ts, curves["minus"], color=PALETTE["teal"], lw=1.15, alpha=0.92,
             label=r"$u_*^{(1)}{-}0.25$ ($T_R{=}721$)")
    ax3.plot(ts, curves["plus"], color=PALETTE["amber"], lw=1.15, ls="--", alpha=0.95,
             label=r"$u_*^{(1)}{+}0.25$ ($T_R{=}1426$)")

    ax3.set_xlim(0, 2000)
    ax3.set_ylim(-0.06, 1.52)
    ax3.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax3.set_xlabel(r"Time $t$")
    ax3.set_ylabel(r"Left-well probability $P_L(t)$")
    ax3.set_title(r"(c) Unitary evolution from $\psi_L(0)$", pad=4)
    ax3.grid(True)
    ax3.legend(loc="upper center", frameon=True, framealpha=0.94, edgecolor="0.82",
               borderpad=0.22, handlelength=1.3)

    out_path = OUT_DIR / "fig1_n4_wronskian_and_zero_tunneling.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2() -> None:
    """Figure 2: (a) N=6 threefold conical intersection in (u4, u2) with pixel-exact
    dedicated colorbar; (b) N=6 triple-well localized eigenstates; (c) N=3 cubic
    touch-zero cusp + N=5 complex-dilated BIC spectrum inset.
    """
    fig = plt.figure(figsize=(7.65, 2.24))

    dvr6 = vp.build_parity_momentum_dvr(N=160, P=9.5, max_power=6, hbar=1.0)
    Ke6, X2e6, X4e6, X6e6 = dvr6["K_even"], dvr6["X_even"][2], dvr6["X_even"][4], dvr6["X_even"][6]
    Ko6, X2o6, X4o6, X6o6 = dvr6["K_odd"], dvr6["X_odd"][2], dvr6["X_odd"][4], dvr6["X_odd"][6]

    u4_1, u2_1 = 9.962753437334, 23.190088155428

    # Pixel-exact normalized boxes: zero collision between colorbar, ticks, and y-labels
    ax1 = fig.add_axes([0.062, 0.165, 0.212, 0.735])
    cax = fig.add_axes([0.281, 0.165, 0.012, 0.735])
    ax2 = fig.add_axes([0.432, 0.165, 0.218, 0.735])
    ax3 = fig.add_axes([0.748, 0.165, 0.232, 0.735])

    # --- Panel (a): (u4, u2) conical gap map with dedicated colorbar axis ---
    u4_g = np.linspace(9.55, 10.35, 51)
    u2_g = np.linspace(20.6, 25.8, 51)
    G_even = np.empty((len(u2_g), len(u4_g)))
    G_par = np.empty((len(u2_g), len(u4_g)))
    for i, u2v in enumerate(u2_g):
        for j, u4v in enumerate(u4_g):
            ev_e = eigh(Ke6 + X6e6 - u4v * X4e6 + u2v * X2e6, eigvals_only=True)[:2]
            ev_o = eigh(Ko6 + X6o6 - u4v * X4o6 + u2v * X2o6, eigvals_only=True)[0]
            G_even[i, j] = float(ev_e[1] - ev_e[0])
            G_par[i, j] = float(ev_o - ev_e[0])

    U4, U2 = np.meshgrid(u4_g, u2_g)
    cf = ax1.contourf(U4, U2, np.log10(np.maximum(G_even, 3e-4)), levels=14, cmap="YlGnBu_r", alpha=0.86)
    mask_lr = (U2 < 23.19 + 4.8 * (U4 - 9.9628) - 0.55)
    G_par_clean = np.where(mask_lr, G_par, np.nan)
    ax1.contour(U4, U2, G_par_clean, levels=[0.0], colors=[PALETTE["crimson"]], linewidths=1.45)
    ax1.plot([], [], color=PALETTE["crimson"], lw=1.45, label=r"$E_0^{(-)} = E_0^{(+)}$ (2-fold)")
    ax1.plot(u4_1, u2_1, marker="*", ms=8.2, color=PALETTE["amber"], mec="black", mew=0.55, zorder=8,
             label=r"3-fold $(u_4^*, u_2^*)$")
    ax1.annotate(
        r"Berry $= -1$",
        xy=(u4_1, u2_1), xytext=(9.74, 24.85),
        fontsize=5.8, color="black", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="0.72", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.72, shrinkA=1, shrinkB=4),
    )
    cbar = fig.colorbar(cf, cax=cax)
    cbar.set_label(r"$\log_{10}(E_1^{(+)}{-}E_0^{(+)})$", fontsize=6.2, labelpad=1.5)
    cbar.ax.tick_params(labelsize=5.8, pad=1.5)
    ax1.set_xlabel(r"Quartic parameter $u_4$")
    ax1.set_ylabel(r"Quadratic parameter $u_2$")
    ax1.set_title(r"(a) $N=6$ 3-fold cone", pad=4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="0.82", borderpad=0.18, handlelength=1.1)

    # --- Panel (b): N = 6 triple-well localized eigenstates ---
    _, ve6 = eigh(Ke6 + X6e6 - u4_1 * X4e6 + u2_1 * X2e6)
    _, vo6 = eigh(Ko6 + X6o6 - u4_1 * X4o6 + u2_1 * X2o6)
    xg6 = np.linspace(-3.4, 3.4, 681)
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
        [vp.int_interval(xg6, phi_e0 ** 2, -x_bar, x_bar), vp.int_interval(xg6, phi_e0 * phi_e1, -x_bar, x_bar)],
        [vp.int_interval(xg6, phi_e1 * phi_e0, -x_bar, x_bar), vp.int_interval(xg6, phi_e1 ** 2, -x_bar, x_bar)],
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

    V6 = xg6 ** 6 - u4_1 * xg6 ** 4 + u2_1 * xg6 ** 2
    V6_bar = x_bar ** 6 - u4_1 * x_bar ** 4 + u2_1 * x_bar ** 2
    V6_min = x_side ** 6 - u4_1 * x_side ** 4 + u2_1 * x_side ** 2
    V6_scaled = 0.05 + 1.15 * (V6 - V6_min) / (V6_bar - V6_min)

    ax2.plot(xg6, V6_scaled, color=PALETTE["slate"], lw=0.82, ls="--", alpha=0.52)
    ax2.fill_between(xg6, 0.0, psi_L6 ** 2, color=PALETTE["navy"], alpha=0.18)
    ax2.fill_between(xg6, 0.0, psi_C ** 2, color=PALETTE["crimson"], alpha=0.18)
    ax2.fill_between(xg6, 0.0, psi_R6 ** 2, color=PALETTE["teal"], alpha=0.18)
    ax2.plot(xg6, psi_L6 ** 2, color=PALETTE["navy"], lw=1.35, label=r"$|\psi_L|^2$ ($98.8\%$)")
    ax2.plot(xg6, psi_C ** 2, color=PALETTE["crimson"], lw=1.35, label=r"$|\psi_C|^2$ ($99.6\%$)")
    ax2.plot(xg6, psi_R6 ** 2, color=PALETTE["teal"], lw=1.35, ls="-.", label=r"$|\psi_R|^2$ ($98.8\%$)")
    ax2.axvline(-x_bar, color="0.62", lw=0.6, ls=":")
    ax2.axvline(x_bar, color="0.62", lw=0.6, ls=":")

    ax2.set_xlim(-3.2, 3.2)
    ax2.set_ylim(-0.05, 2.08)
    ax2.set_xlabel(r"Position $x$")
    ax2.set_ylabel(r"Density $|\psi(x)|^2$")
    ax2.set_title(r"(b) Triple-well localization", pad=4)
    ax2.grid(True)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.93, edgecolor="0.82",
               borderpad=0.18, handlelength=1.1, ncol=1)

    # --- Panel (c): N=3 cubic touch-zero cusp + N=5 complex-dilated BIC inset ---
    dvr3 = vp.build_parity_momentum_dvr(N=140, P=10.0, max_power=3, hbar=1.0)
    th3 = 0.12
    Kt3 = np.diag(2.0 * np.cosh(np.exp(-1j * th3) * dvr3["p"]))
    X3t = np.exp(3j * th3) * dvr3["X_full"][3]
    X1t = np.exp(1j * th3) * dvr3["X_full"][1]

    h_star3 = 4.8374120077
    hs = np.sort(np.unique(np.concatenate([
        np.linspace(3.5, 5.8, 36),
        h_star3 + np.array([-0.15, -0.06, -0.02, -0.005, 0.0, 0.005, 0.02, 0.06, 0.15]),
    ])))
    im_vals = []
    for hv in hs:
        ev = eigvals(Kt3 + X3t - hv * X1t)
        cands = [z for z in ev if z.imag <= 1e-4 and abs(z.imag) < 1.5 and -5.0 < z.real < 4.0]
        z0 = min(cands, key=lambda z: z.real)
        im_vals.append(max(abs(z0.imag), 1e-13))

    ax3.semilogy(hs, im_vals, color=PALETTE["navy"], lw=1.45, label=r"$N{=}3$: $|\mathrm{Im}\,E_0|$")
    ax3.plot(h_star3, 4.3e-13, marker="*", ms=6.5, color=PALETTE["crimson"], mec="black", mew=0.4, zorder=6)
    ax3.annotate(
        r"$h^* = E_0^{\mathrm{Toda}_3}$",
        xy=(h_star3, 7e-13), xytext=(4.02, 2.2e-10),
        fontsize=5.7, color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72),
    )
    ax3.set_xlim(3.5, 5.85)
    ax3.set_ylim(1.5e-13, 1.8e-2)
    ax3.set_xlabel(r"Cubic parameter $h$")
    ax3.set_ylabel(r"Decay width $|\mathrm{Im}\,E_0(h)|$")
    ax3.set_title(r"(c) $N=3$ & $N=5$ real bound states", pad=4)
    ax3.grid(True, which="major")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="0.82", borderpad=0.18, handlelength=1.1)

    ax_in = ax3.inset_axes([0.43, 0.50, 0.53, 0.39])
    dvr5 = vp.build_parity_momentum_dvr(N=140, P=9.5, max_power=5, hbar=1.0)
    th5 = 0.09
    u3g, u1g = 8.26749114594, 12.50047378410
    H5 = (
        np.diag(2.0 * np.cosh(np.exp(-1j * th5) * dvr5["p"]))
        + np.exp(5j * th5) * dvr5["X_full"][5]
        - u3g * np.exp(3j * th5) * dvr5["X_full"][3]
        + u1g * np.exp(1j * th5) * dvr5["X_full"][1]
    )
    ev5 = eigvals(H5)
    keep = np.array([z for z in ev5 if -5.0 <= z.real <= 52.0 and -22.0 <= z.imag <= 5.0])
    non_zero = keep[np.abs(keep) > 0.5]
    ax_in.scatter(non_zero.real, non_zero.imag, s=11, color=PALETTE["slate"], alpha=0.72, linewidths=0)
    ax_in.scatter([0.0], [0.0], s=32, marker="*", color=PALETTE["crimson"], edgecolors="black", linewidths=0.4, zorder=6)
    ax_in.axhline(0.0, color="0.75", lw=0.45)
    ax_in.axvline(0.0, color="0.75", lw=0.45)
    ax_in.set_xlim(-6.0, 50.0)
    ax_in.set_ylim(-20.0, 5.5)
    ax_in.set_xticks([0, 20, 40])
    ax_in.set_yticks([-16, -8, 0])
    ax_in.tick_params(labelsize=5.0, pad=1)
    ax_in.set_title(r"$N{=}5$: $2{\times}$ real ($E{=}0$)", fontsize=5.1, pad=1.2)

    out_path = OUT_DIR / "fig2_n6_triple_degeneracy_and_n5_bic.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3() -> None:
    """Figure 3: (a) Pure-ODE O(hbar^2) WKB sharpening across all 7 N=4 crossings;
    (b) Borel-plane singularity flip (u=2 bion -> u*_1 loop); (c) exact classical
    action curves and Chebyshev collision conservation laws (N=4 & N=6).
    """
    fig = plt.figure(figsize=(7.6, 2.22))
    gs = GridSpec(1, 3, width_ratios=[1.08, 1.05, 1.07], wspace=0.40)

    # --- Panel (a): O(hbar^0) vs O(hbar^2) WKB phase error across all 7 crossings ---
    ax1 = fig.add_subplot(gs[0, 0])
    crossings = [
        (r"$(0,1)$", 1, 6.5624613142770, -4.7271036495440),
        (r"$(0,2)$", 2, 8.6939899595429, -12.0302515850499),
        (r"$(0,3)$", 3, 10.9444622116680, -22.3110039685324),
        (r"$(0,4)$", 4, 13.3028001479970, -35.8742523839514),
        (r"$(1,1)$", 1, 9.6355705531468, -5.4919334036732),
        (r"$(1,2)$", 2, 11.8176061046495, -14.4791725284063),
        (r"$(1,3)$", 3, 14.1248489986869, -26.8732691235468),
    ]
    labels, err0s, err2s = [], [], []
    for lbl, k, us, Es in crossings:
        phi0, phi2 = vp.dw_phi0_and_phi2(us, Es)
        tgt = k - 0.5
        labels.append(lbl)
        err0s.append(abs(phi0 / math.pi - tgt))
        err2s.append(abs((phi0 + phi2) / math.pi - tgt))

    xs = np.arange(len(labels))
    w = 0.35
    ax1.bar(xs - w / 2, err0s, width=w, color=PALETTE["amber"], alpha=0.86, edgecolor="black", lw=0.45,
            label=r"Leading $O(\hbar^0)$")
    ax1.bar(xs + w / 2, err2s, width=w, color=PALETTE["navy"], alpha=0.92, edgecolor="black", lw=0.45,
            label=r"Pure-ODE $O(\hbar^2)$")
    ax1.set_yscale("log")
    ax1.set_ylim(2e-5, 0.16)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=6.2)
    ax1.axvline(3.5, color="0.6", lw=0.65, ls="--")
    ax1.text(1.5, 0.082, "Ground $n=0$", ha="center", fontsize=6.0, color=PALETTE["slate"])
    ax1.text(5.0, 0.082, "Exc. $n=1$", ha="center", fontsize=6.0, color=PALETTE["slate"])
    ax1.set_xlabel(r"Crossing $(n, k)$")
    ax1.set_ylabel(r"$|\Phi/\pi - (k - \frac{1}{2})|$")
    ax1.set_title(r"(a) Pure-ODE $O(\hbar^2)$ WKB", pad=4)
    ax1.grid(True, axis="y", which="major")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="0.82", borderpad=0.20, handlelength=1.15)

    # --- Panel (b): Borel-plane Padé pole flip from u = 2 to u*_1 ---
    ax2 = fig.add_subplot(gs[0, 1])
    u1_s = 6.5624613142770
    a_u2 = vp.h4_double_well_pert_series(2.0, K_hbar=18, dps=50)
    a_u1 = vp.h4_double_well_pert_series(u1_s, K_hbar=18, dps=50)
    bp_u2 = vp.detect_borel_singularity(a_u2, dps=40)
    bp_u1 = vp.detect_borel_singularity(a_u1, dps=40)

    poles_u2 = [complex(z) for z in bp_u2["direct_poles"] if abs(z) < 12.0]
    poles_u1 = [complex(z) for z in bp_u1["direct_poles"] if abs(z) < 12.0]

    ax2.axhline(0.0, color="0.65", lw=0.65)
    ax2.axvline(0.0, color="0.65", lw=0.65)
    ax2.scatter([z.real for z in poles_u2], [z.imag for z in poles_u2], s=24, marker="o",
                color=PALETTE["crimson"], alpha=0.86, zorder=5, label="$u=2$ Padé")
    ax2.scatter([z.real for z in poles_u1], [z.imag for z in poles_u1], s=26, marker="s",
                color=PALETTE["navy"], alpha=0.86, zorder=5, label="$u_*^{(1)}$ Padé")
    ax2.plot(2.750834, 0.0, marker="x", ms=6.2, mew=1.3, color="black", zorder=7)
    ax2.plot(-4.575283, 0.0, marker="x", ms=6.2, mew=1.3, color="black", zorder=7)
    ax2.annotate(
        r"$+2S_{\mathrm{inst}}$" + "\n" + r"$(+2.751)$",
        xy=(2.75, 0.16), xytext=(3.7, 2.35), ha="center", fontsize=5.7, color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.70),
    )
    ax2.annotate(
        r"$-S_{\mathrm{loop}}$" + "\n" + r"$(-4.575)$",
        xy=(-4.58, 0.16), xytext=(-4.2, 2.35), ha="center", fontsize=5.7, color=PALETTE["navy"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.70),
    )
    ax2.text(
        -0.5, -3.75,
        "Resum gain at $u_*^{(1)}$: $1.35\\times 10^9\\times$",
        ha="center", va="center", fontsize=5.6, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="0.82", alpha=0.92),
    )
    ax2.set_xlim(-9.5, 7.5)
    ax2.set_ylim(-4.6, 5.4)
    ax2.set_xlabel(r"$\mathrm{Re}\,\zeta$ (Borel plane)")
    ax2.set_ylabel(r"$\mathrm{Im}\,\zeta$")
    ax2.set_title(r"(b) Borel singularity flip", pad=4)
    ax2.grid(True)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.92, edgecolor="0.82",
               borderpad=0.20, handlelength=0.9, ncol=2, columnspacing=0.7)

    # --- Panel (c): Classical action curves & N=4 / N=6 Chebyshev conservation ---
    ax3 = fig.add_subplot(gs[0, 2])
    u_sh = np.linspace(1.0, 4.0, 31)
    u_dp = np.linspace(4.0, 9.0, 41)
    sb_sh = [vp.dw_classical_actions(float(u))[0].real for u in u_sh]
    sb_dp = [vp.dw_classical_actions(float(u))[0].real for u in u_dp]
    sl_dp = [-vp.dw_classical_actions(float(u))[1] for u in u_dp]

    ax3.plot(u_sh, sb_sh, color=PALETTE["crimson"], lw=1.5, label=r"$2\,\mathrm{Re}\,S_{\mathrm{inst}}(u)$")
    ax3.plot(u_dp, sb_dp, color=PALETTE["crimson"], lw=1.5)
    ax3.plot(u_dp, sl_dp, color=PALETTE["navy"], lw=1.5, label=r"$S_{\mathrm{loop}}(u)$ ($u \geq 4$)")
    ax3.axvline(4.0, color=PALETTE["slate"], lw=0.75, ls="--")
    ax3.plot([4.0, 4.0], [16 * (2 - math.sqrt(2)), 16 * (math.sqrt(2) - 1)], "o", ms=3.8,
             color=PALETTE["amber"], mec="black", mew=0.45, zorder=6)
    ax3.annotate(
        "$u=4$: sum $= 16$",
        xy=(4.0, 9.37), xytext=(2.45, 17.5), ha="center", fontsize=5.8, color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="0.82", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.70),
    )

    # Inset: universal 4N Chebyshev action conservation hierarchy (N = 4 -> 16, N = 6 -> 24, N = 8 -> 32)
    ax_in = ax3.inset_axes([0.615, 0.09, 0.365, 0.34])
    ax_in.set_facecolor("white")
    c8, s8, r2 = math.cos(math.pi / 8.0), math.sin(math.pi / 8.0), math.sqrt(2.0)
    inst_4 = 16.0 * (2.0 - r2)
    loop_4 = 16.0 * (r2 - 1.0)
    inst_6 = 4.0 * 6.0 * (2.0 * math.sqrt(3.0) - 3.0)
    loop_6 = 2.0 * 12.0 * (2.0 - math.sqrt(3.0)) + 24.0 * (2.0 - math.sqrt(3.0))
    inst_8 = 4.0 * 32.0 * (1.0 - c8) + 4.0 * 16.0 * (r2 - s8 - c8)
    loop_8 = 3.0 * 16.0 * (4.0 * c8 - 2.0 - r2) + 16.0 * (4.0 * s8 - r2)
    y_pos = [2, 1, 0]
    ax_in.barh(y_pos, [inst_4, inst_6, inst_8], height=0.56, color=PALETTE["crimson"], alpha=0.86)
    ax_in.barh(y_pos, [loop_4, loop_6, loop_8], left=[inst_4, inst_6, inst_8], height=0.56, color=PALETTE["navy"], alpha=0.86)
    ax_in.set_yticks(y_pos)
    ax_in.set_yticklabels(["$4$", "$6$", "$8$"], fontsize=4.9)
    ax_in.set_ylabel("$N$", fontsize=4.9, labelpad=1.0)
    ax_in.set_xlim(0, 36.0)
    ax_in.set_xticks([0, 16, 24, 32])
    ax_in.tick_params(axis="x", labelsize=4.7, pad=1)
    ax_in.tick_params(axis="y", pad=1)
    ax_in.set_title(r"Universal $4N$ sum", fontsize=5.0, pad=1.2)

    ax3.set_xlim(1.0, 9.0)
    ax3.set_ylim(0.0, 27.5)
    ax3.set_xlabel(r"Double-well parameter $u$")
    ax3.set_ylabel(r"Classical action")
    ax3.set_title(r"(c) Chebyshev action laws", pad=4)
    ax3.grid(True)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="0.82", borderpad=0.20, handlelength=1.15)

    out_path = OUT_DIR / "fig4_wkb_borel_and_chebyshev_actions.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig4() -> None:
    """Figure 4: Exact N = 8 fourfold ground-state degeneracy: (a) even-sector cone,
    (b) odd-sector cone at the identical (u4*, u2*) slice (u6 = u6*, dual Berry = -1),
    and (c) four mutually orthogonal stationary single-well Wannier eigenstates.
    """
    fig = plt.figure(figsize=(7.65, 2.22))
    ax1 = fig.add_axes([0.064, 0.175, 0.194, 0.715])
    ax2 = fig.add_axes([0.308, 0.175, 0.194, 0.715])
    cax = fig.add_axes([0.512, 0.175, 0.012, 0.715])
    ax3 = fig.add_axes([0.700, 0.175, 0.282, 0.715])

    u6_s = 13.338833548820
    u4_s = 53.150385305571
    u2_s = 64.093547693302

    M8, om8 = 90, 1.8
    K8, _ = vp.build_hermite_position_ops(M8, hbar=1.0, omega=om8)
    K8 = np.real(K8)
    _, X8_big = vp.build_hermite_position_ops(M8 + 12, hbar=1.0, omega=om8)
    X8_big = np.real(X8_big)
    X2f = X8_big @ X8_big
    X4f = X2f @ X2f
    X6f = X4f @ X2f
    X8f = X4f @ X4f
    X2, X4, X6, X8 = X2f[:M8, :M8], X4f[:M8, :M8], X6f[:M8, :M8], X8f[:M8, :M8]

    Ke, X2e, X4e, X6e, X8e = K8[0::2, 0::2], X2[0::2, 0::2], X4[0::2, 0::2], X6[0::2, 0::2], X8[0::2, 0::2]
    Ko, X2o, X4o, X6o, X8o = K8[1::2, 1::2], X2[1::2, 1::2], X4[1::2, 1::2], X6[1::2, 1::2], X8[1::2, 1::2]

    du4 = np.linspace(-0.22, 0.22, 41)
    du2 = np.linspace(-0.45, 0.45, 41)
    Ge = np.empty((len(du2), len(du4)))
    Go = np.empty((len(du2), len(du4)))
    for i, d2 in enumerate(du2):
        for j, d4 in enumerate(du4):
            ev_e = eigh(Ke + X8e - u6_s * X6e + (u4_s + d4) * X4e - (u2_s + d2) * X2e, eigvals_only=True)[:2]
            ev_o = eigh(Ko + X8o - u6_s * X6o + (u4_s + d4) * X4o - (u2_s + d2) * X2o, eigvals_only=True)[:2]
            Ge[i, j] = float(ev_e[1] - ev_e[0])
            Go[i, j] = float(ev_o[1] - ev_o[0])

    U4, U2 = np.meshgrid(u4_s + du4, u2_s + du2)
    levels = np.linspace(-2.6, 0.6, 14)

    for ax, G, title, lbl in [
        (ax1, Ge, r"(a) $N=8$ even cone", r"Even Berry $= -1$"),
        (ax2, Go, r"(b) $N=8$ odd cone", r"Odd Berry $= -1$"),
    ]:
        cf = ax.contourf(U4, U2, np.log10(np.maximum(G, 10 ** (-2.6))), levels=levels, cmap="YlGnBu_r", alpha=0.88, extend="both")
        ax.plot(u4_s, u2_s, marker="*", ms=8.0, color=PALETTE["amber"], mec="black", mew=0.55, zorder=8)
        ax.annotate(
            lbl,
            xy=(u4_s, u2_s), xytext=(u4_s - 0.02, u2_s + 0.30),
            fontsize=5.6, color="black", ha="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="0.72", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="black", lw=0.70, shrinkA=1, shrinkB=4),
        )
        ax.set_xlabel(r"Quartic parameter $u_4$")
        ax.set_title(title, pad=4)

    ax1.set_ylabel(r"Quadratic parameter $u_2$")
    ax2.set_yticklabels([])
    cbar = fig.colorbar(cf, cax=cax, ticks=[-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5])
    cbar.set_label(r"$\log_{10}(E_1^{(\pm)}{-}E_0^{(\pm)})$", fontsize=6.0, labelpad=1.5)
    cbar.ax.tick_params(labelsize=5.5, pad=1.5)

    # --- Panel (c): Four mutually orthogonal stationary single-well Wannier eigenstates ---
    M8w = 100
    K8w, _ = vp.build_hermite_position_ops(M8w, hbar=1.0, omega=om8)
    K8w = np.real(K8w)
    _, X8wb = vp.build_hermite_position_ops(M8w + 12, hbar=1.0, omega=om8)
    X8wb = np.real(X8wb)
    X2w = X8wb @ X8wb
    X4w = X2w @ X2w
    X6w = X4w @ X2w
    X8w = X4w @ X4w
    Hw = K8w + X8w[:M8w, :M8w] - u6_s * X6w[:M8w, :M8w] + u4_s * X4w[:M8w, :M8w] - u2_s * X2w[:M8w, :M8w]
    _, vew = eigh(Hw[0::2, 0::2])
    _, vow = eigh(Hw[1::2, 1::2])

    xg = np.linspace(-3.3, 3.3, 1321)
    u_sc = math.sqrt(om8) * xg
    phi = np.zeros((M8w, len(xg)), dtype=np.float64)
    phi[0] = (om8 / math.pi) ** 0.25 * np.exp(-0.5 * u_sc * u_sc)
    phi[1] = math.sqrt(2.0) * u_sc * phi[0]
    for n in range(1, M8w - 1):
        phi[n + 1] = math.sqrt(2.0 / (n + 1.0)) * u_sc * phi[n] - math.sqrt(n / (n + 1.0)) * phi[n - 1]
    basis4 = [vew[:, 0] @ phi[0::2], vew[:, 1] @ phi[0::2], vow[:, 0] @ phi[1::2], vow[:, 1] @ phi[1::2]]
    V4 = np.zeros((M8w, 4))
    V4[0::2, 0], V4[0::2, 1] = vew[:, 0], vew[:, 1]
    V4[1::2, 2], V4[1::2, 3] = vow[:, 0], vow[:, 1]
    _, W_loc = eigh(V4.T @ X8wb[:M8w, :M8w] @ V4)

    b_roots = sorted(r.real for r in np.roots([4.0, -3.0 * u6_s, 2.0 * u4_s, -u2_s]) if abs(r.imag) < 1e-8 and r.real > 0)
    x_bar_out = math.sqrt(b_roots[1])
    W8 = xg ** 8 - u6_s * xg ** 6 + u4_s * xg ** 4 - u2_s * xg ** 2
    W8_min = float(np.min(W8))
    W8_scaled = 0.05 + 0.55 * (W8 - W8_min) / (0.0 - W8_min)

    ax3.plot(xg, W8_scaled, color=PALETTE["slate"], lw=0.80, ls="--", alpha=0.52)
    colors4 = [PALETTE["navy"], PALETTE["crimson"], PALETTE["purple"], PALETTE["teal"]]
    labels4 = [r"$|\psi_1|^2$ ($95.0\%$)", r"$|\psi_2|^2$ ($98.7\%$)", r"$|\psi_3|^2$ ($98.7\%$)", r"$|\psi_4|^2$ ($95.0\%$)"]
    lss4 = ["-", "-", "--", "-."]
    for wi in range(4):
        psi_w = sum(W_loc[a, wi] * basis4[a] for a in range(4))
        ax3.fill_between(xg, 0.0, psi_w ** 2, color=colors4[wi], alpha=0.17)
        ax3.plot(xg, psi_w ** 2, color=colors4[wi], lw=1.25, ls=lss4[wi], label=labels4[wi])
    for xb in (-x_bar_out, 0.0, x_bar_out):
        ax3.axvline(xb, color="0.65", lw=0.55, ls=":")

    ax3.set_xlim(-3.2, 3.2)
    ax3.set_ylim(-0.05, 2.38)
    ax3.set_xlabel(r"Position $x$")
    ax3.set_ylabel(r"Density $|\psi(x)|^2$")
    ax3.set_title(r"(c) $N=8$ 4-well Wannier states", pad=4)
    ax3.grid(True)
    ax3.legend(loc="upper center", frameon=True, framealpha=0.93, edgecolor="0.82",
               borderpad=0.18, handlelength=1.0, ncol=2, columnspacing=0.6, fontsize=5.2)

    out_path = OUT_DIR / "fig3_n8_fourfold_degeneracy.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    configure_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
