"""The factor lambda, its level curves and the conformal map of Section 4.

The law used is the one with transform psi(0.9 z), psi that of the three-arc law, so that
psi is analytic in a neighbourhood of the closed disc.
"""
import numpy as np

from common import (AQUA, BLACK, BLUE, EXAMPLE, ORANGE, RADII, S, VIOLET, clean, plt, psi,
                    record, require, save, solve_fixed_point, theta_axis)

R0 = 0.9
# the law with transform psi(R0 z) as functions of z
def psi0(z):
    return psi(R0 * np.asarray(z), EXAMPLE)


def S0(z):
    return S(R0 * np.asarray(z), EXAMPLE)


def h0(w):
    w = np.asarray(w, dtype=complex)
    small = np.abs(w) < 1e-12
    ww = np.where(small, 1e-12, w)
    p = psi0(ww)
    m1 = R0 * sum(wt * np.sin(a) / a for a, wt in EXAMPLE if a < np.pi - 1e-12)
    return np.where(small, m1, p / (1 + p) / ww)


def lam(r, th):
    z = r * np.exp(1j * th)
    p = psi0(z)
    return np.log(r) / np.log(np.abs(p / (1 + p)))


def level(lam0, th):
    """Radius of the level curve lambda = lam0 along each angle, by bisection."""
    lo = np.full(th.shape, 1e-12)
    hi = np.full(th.shape, 1 - 1e-13)
    for _ in range(80):
        mid = (lo + hi) / 2
        big = lam(mid, th) > lam0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    return (lo + hi) / 2


def zeta0(theta, p, r):
    """zeta(z) for the free power p of the law psi0, z = r e^{i theta}."""
    theta = np.asarray(theta, dtype=float)

    def g(z, w):
        return z * np.exp((p - 1) * np.log(h0(w)))

    radii = [x for x in RADII if x < r] + [r]
    m1 = h0(np.array(0.0))
    return solve_fixed_point(lambda s: s * np.exp(1j * theta), g,
                             radii[0] * np.exp(1j * theta) * m1 ** (p - 1), radii)


def kernel(ell, phi):
    return np.sinh(ell) / (ell * (np.cosh(ell) - np.cos(phi)))


def draw_monotone():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
    r = np.linspace(1e-4, 1 - 1e-6, 1500)
    for th, col, st in [(0.3, BLUE, "-"), (np.pi / 2, ORANGE, "--"), (2.8, AQUA, "-.")]:
        v = lam(r, np.full(r.shape, th))
        require(np.max(np.diff(v)) < 0, "lambda is not decreasing along a radius")
        label = r"$\arg z=\pi/2$" if abs(th - np.pi / 2) < 1e-9 else r"$\arg z=%g$" % th
        axes[0].plot(r, v, color=col, ls=st, label=label)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel(r"$|z|$")
    axes[0].set_title(r"$\lambda$ along three radii")
    axes[0].legend(loc="lower left")
    ell = np.linspace(0.02, 3, 600)
    for phi, label, col, st in [(0.5, r"$\phi=1/2$", BLUE, "-"), (1.0, r"$\phi=1$", ORANGE, "--"),
                                (2.0, r"$\phi=2$", AQUA, "-."), (np.pi, r"$\phi=\pi$", VIOLET, ":")]:
        v = kernel(ell, phi)
        require(np.max(np.diff(v)) < 0, "kernel quotient not decreasing")
        axes[1].plot(ell, v, color=col, ls=st, label=label)
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.2, 0.5, 1, 2, 5])
    axes[1].set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    axes[1].minorticks_off()
    axes[1].set_xlim(0, 3)
    axes[1].set_xlabel(r"$\ell$")
    axes[1].set_title(r"$\sinh\ell/(\ell\,(\cosh\ell-\cos\phi))$")
    axes[1].legend(loc="upper right")
    for ax in axes:
        clean(ax)
    fig.tight_layout()
    save(fig, "fig_lambda_monotone")


def circle(ax):
    t = np.linspace(0, 2 * np.pi, 500)
    ax.plot(np.cos(t), np.sin(t), color=BLACK, lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    ax.axis("off")


def draw_conformal():
    lam0 = 0.5
    p = 1 / (1 - lam0)
    th = np.linspace(0, 2 * np.pi, 721)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    gamma = level(lam0, th) * np.exp(1j * th)
    inner = [(0.6, ORANGE), (0.7, AQUA), (0.8, VIOLET)]
    rays = [k * np.pi / 4 for k in range(8)]
    ax0, ax1 = axes[0], axes[1]
    circle(ax0)
    circle(ax1)
    ax0.fill(gamma.real, gamma.imag, color=BLUE, alpha=0.12, lw=0)
    ax0.plot(gamma.real, gamma.imag, color=BLUE, lw=1.5)
    for l, col in inner:
        z = level(l, th) * np.exp(1j * th)
        ax0.plot(z.real, z.imag, color=col, lw=1.0)
        # the same curve seen through Phi: lambda_p = p lambda - (p - 1)
        w = z * np.exp(-(p - 1) * np.log(h0(z)))
        ax1.plot(w.real, w.imag, color=col, lw=1.0)
        lp = np.log(np.abs(w)) / np.log(np.abs(psi0(z) / (1 + psi0(z))))
        require(np.max(np.abs(lp - (p * l - (p - 1)))) < 1e-6, "lambda_p transformation")
    # Phi on Gamma lies on the unit circle
    w = gamma * np.exp(-(p - 1) * np.log(h0(gamma)))
    on_circle = float(np.max(np.abs(np.abs(w) - 1)))
    require(on_circle < 1e-9, "Phi does not send Gamma to the circle")
    ax1.plot(w.real, w.imag, color=BLUE, lw=1.5)
    # preimages of the rays
    radii = np.linspace(0.01, 1.0, 100)
    for t in rays:
        zr = np.array([zeta0(np.array([t]), p, min(r, 1 - 1e-9))[0][0] for r in radii])
        ax0.plot(zr.real, zr.imag, color=BLACK, lw=0.5)
        ax1.plot(radii * np.cos(t), radii * np.sin(t), color=BLACK, lw=0.5)
    ax0.set_title(r"$\Omega=\{\lambda>1/2\}$ in $\mathbb{D}$", pad=2)
    ax1.set_title(r"$z=\Phi(\zeta)$, $p=2$", pad=2)

    # J_p on the circle against p J on Gamma
    ax2 = axes[2]
    tt = np.linspace(0.01, np.pi - 0.01, 600)
    step = 1e-5
    zc, res = zeta0(tt, p, 1.0)
    zp, _ = zeta0(tt + step, p, 1.0)
    zm, _ = zeta0(tt - step, p, 1.0)
    require(res < 1e-10, "zeta did not converge on the circle")
    sp = (psi0(zp) - psi0(zm)) / (2j * step)
    jp = -(1 / sp).imag
    q = psi0(zc)
    lz = np.log(np.abs(zc)) / np.log(np.abs(q / (1 + q)))
    pj = p * (lz * (1 / (q * (1 + q))).imag - (1 / S0(zc)).imag)
    err = float(np.max(np.abs(jp - pj) / np.abs(pj)))
    require(err < 1e-5, "J_p differs from p J")
    require(jp.min() > 0, "J_p is not positive on the circle")
    ax2.plot(tt, jp, color=BLUE, lw=2.8, alpha=0.45, label=r"$J_p(e^{i\theta})$")
    ax2.plot(tt, pj, color=BLACK, lw=0.9, ls="--", label=r"$p\,J(\zeta(e^{i\theta}))$")
    theta_axis(ax2, half=True)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"$\theta$")
    ax2.legend(loc="upper center")
    clean(ax2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_level_curves")
    record("fig_level_curves", {
        "largest_distance_of_Phi_Gamma_from_circle": float("%.1e" % on_circle),
        "largest_relative_difference_Jp_pJ": float("%.1e" % err),
        "least_Jp_on_circle": float("%.3e" % jp.min()),
    })


if __name__ == "__main__":
    draw_monotone()
    draw_conformal()
