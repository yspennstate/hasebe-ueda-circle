"""The densities 1 + 2 Re psi(r e^{i theta}) of the three-arc law (Lemma 2.1)."""
import numpy as np

from common import (AQUA, BLUE, EXAMPLE, GRAY, ORANGE, VIOLET, clean, density, plt, record,
                    require, save, step_density, theta_axis)

RADII = [(0.5, VIOLET, "-."), (0.8, AQUA, "--"), (0.95, ORANGE, "-"), (0.99, BLUE, "-")]


def main():
    theta = np.linspace(-np.pi, np.pi, 4001)
    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    ax.plot(theta, step_density(theta, EXAMPLE), color=GRAY, lw=1.0, ls=":", label=r"$\mu$")
    values = {}
    half = theta >= 0
    for r, colour, style in RADII:
        f = density(r, theta, EXAMPLE)
        rise = float(np.max(np.diff(f[half])))
        require(rise < 1e-9, "radial density is not non-increasing")
        ax.plot(theta, f, color=colour, ls=style, lw=1.0, label=r"$r=%g$" % r)
        values["r%g_at_0" % r] = round(float(density(r, 0.0, EXAMPLE)), 5)
        values["r%g_at_pi" % r] = round(float(density(r, np.pi, EXAMPLE)), 5)
    theta_axis(ax)
    ax.set_ylim(0, 2.55)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$1+2\,\mathrm{Re}\,\psi(re^{i\theta})$")
    ax.legend(loc="upper right")
    clean(ax)
    save(fig, "fig_radial_smoothing")
    record("fig_radial_smoothing", values)


if __name__ == "__main__":
    main()
