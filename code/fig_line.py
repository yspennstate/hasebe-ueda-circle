"""From the circle to the line (proof of Corollary 1.2).

mu = nu is the uniform law on [-1, 1]; e^{i eps X} then has the uniform law on the
arc |theta| <= eps.
"""
import numpy as np

from common import AQUA, BLACK, BLUE, ORANGE, VIOLET, arc, clean, plt, psi, record, require, save, zeta

EPS = [(0.75, ORANGE, "--"), (0.5, AQUA, "-."), (0.25, VIOLET, (0, (1, 1)))]


def line_density(x):
    """Density of the free additive convolution of two uniform laws on [-1, 1]."""
    def G(z):
        return 0.5 * np.log((z + 1) / (z - 1))

    w = x + 2j
    for height in [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8]:
        z = x + 1j * height
        for _ in range(60):
            res = 2 * w - 1 / G(w) - z
            if np.max(np.abs(res)) < 1e-13:
                break
            d = 1e-7 * np.maximum(w.imag, 1e-4)
            slope = 2 - (1 / G(w + d) - 1 / G(w - d)) / (2 * d)
            new = w - res / slope
            new = np.where(new.imag <= 0, w.real - (res / slope).real + 1j * w.imag / 2, new)
            w = new
    require(np.max(np.abs(2 * w - 1 / G(w) - (x + 1e-8j))) < 1e-8, "line subordination")
    return -G(w).imag / np.pi


def circle_density(x, eps):
    """Density at x of (1/(i eps)) log U_eps, U_eps = e^{i eps X} e^{i eps Y}."""
    law = arc(eps)
    theta = np.abs(eps * x)
    theta = np.maximum(theta, 1e-9)
    w, res = zeta(theta, law, 2.0, 1 - 1e-7)
    require(res < 1e-9, "circle fixed point")
    return eps * (1 + 2 * psi(w, law).real) / (2 * np.pi)


def main():
    x = np.linspace(-2.1, 2.1, 1001)
    lim = line_density(x)
    mass = float(np.sum((lim[1:] + lim[:-1]) / 2) * (x[1] - x[0]))
    var = float(np.sum((lim * x ** 2)[1:] + (lim * x ** 2)[:-1]) / 2 * (x[1] - x[0]))
    fourth = float(np.sum((lim * x ** 4)[1:] + (lim * x ** 4)[:-1]) / 2 * (x[1] - x[0]))
    require(abs(mass - 1) < 2e-3 and abs(var - 2 / 3) < 2e-3 and abs(fourth - 38 / 45) < 3e-3,
            "moments of the limit law")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.3))
    values = {"limit_mass": round(mass, 5), "limit_second_moment": round(var, 5),
              "limit_fourth_moment": round(fourth, 5)}
    axes[0].plot(x, lim, color=BLUE, lw=2.8, alpha=0.45, label=r"$\mu\boxplus\nu$")
    for eps, col, st in EPS:
        f = circle_density(x, eps)
        axes[0].plot(x, f, color=col, ls=st, lw=1.0, label=r"$Z_\varepsilon,\ \varepsilon=%g$" % eps)
        diff = f - lim
        axes[1].plot(x, diff, color=col, ls=st, lw=1.0)
        values["eps%g_largest_difference" % eps] = float("%.3e" % np.max(np.abs(diff)))
    axes[0].set_ylim(0, 0.52)
    axes[0].set_title("densities")
    axes[0].legend(loc="upper center", ncol=2, fontsize=7)
    axes[1].axhline(0, color=BLACK, lw=0.5)
    axes[1].set_title(r"density of $Z_\varepsilon$ minus density of $\mu\boxplus\nu$")
    for ax in axes:
        ax.set_xlim(-2.1, 2.1)
        ax.set_xlabel(r"$x$")
        clean(ax)
    fig.tight_layout()
    save(fig, "fig_circle_to_line")
    record("fig_circle_to_line", values)


if __name__ == "__main__":
    main()
