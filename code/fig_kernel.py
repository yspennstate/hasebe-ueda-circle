"""The lower bound (4.10) for the denominator of the arc transform."""
import numpy as np

from common import AQUA, BLACK, BLUE, ORANGE, VIOLET, clean, plt, record, require, save

THETA0 = 1.0
INTERVAL = (0.4, 1.6)


def main():
    a = np.linspace(*INTERVAL, 1201)
    c1 = min(np.sin(INTERVAL[0]), np.sin(INTERVAL[1]))
    c = c1 * np.sin(THETA0)
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    least = np.inf
    for ell, col, st in [(1.0, VIOLET, (0, (1, 1))), (0.5, AQUA, "-."), (0.25, ORANGE, "--"),
                         (0.05, BLUE, "-")]:
        z = np.exp(-ell + 1j * THETA0)
        v = np.abs(z + 1 / z - 2 * np.cos(a))
        away = np.abs(a - THETA0) > 1e-3
        least = min(least, float(np.min(v[away] / (c * np.abs(a - THETA0)[away]))))
        ax.plot(a, v, color=col, ls=st, label=r"$\ell=%g$" % ell)
    require(least >= 1, "bound fails")
    ax.plot(a, c * np.abs(a - THETA0), color=BLACK, lw=1.0, label=r"$C\,|a-\theta_0|$")
    ax.set_xlim(*INTERVAL)
    ax.set_ylim(0, 3.0)
    ax.set_xlabel(r"$a$")
    ax.set_ylabel(r"$|z+z^{-1}-2\cos a|$")
    ax.legend(loc="upper center", ncol=3)
    clean(ax)
    save(fig, "fig_kernel_bound")
    record("fig_kernel_bound", {"C": round(float(c), 5),
                                "least_quotient_of_the_two_sides": round(least, 4)})


if __name__ == "__main__":
    main()
