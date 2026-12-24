"""Densities of free products of symmetric unimodal laws (Theorem 1.1)."""
import numpy as np

from common import (BLUE, EXAMPLE, GRAY, ORANGE, arc, clean, moment, plt, psi, record,
                    require, save, step_density, subordination, theta_axis)

PAIRS = [
    (arc(np.pi / 3), arc(np.pi / 3), r"$\mu=\nu=\mu_{\pi/3}$"),
    (arc(2 * np.pi / 3), arc(2 * np.pi / 3), r"$\mu=\nu=\mu_{2\pi/3}$"),
    (EXAMPLE, arc(np.pi / 2), r"$\mu$ three arcs, $\nu=\mu_{\pi/2}$"),
]


def classical(theta, mu, nu):
    """Density of the product of independent variables, exact for arc mixtures."""
    out = np.zeros_like(theta)
    for a, wa in mu:
        for b, wb in nu:
            over = 0
            for shift in (-2 * np.pi, 0, 2 * np.pi):
                lo = np.maximum(-a, theta + shift - b)
                hi = np.minimum(a, theta + shift + b)
                over = over + np.maximum(hi - lo, 0)
            out = out + wa * wb * (np.pi / a) * (np.pi / b) * over / (2 * np.pi)
    return out


def main():
    half = np.linspace(0, np.pi, 2401)[1:-1]
    full = np.concatenate([-half[::-1], half])
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.15), sharex=True)
    values = {}
    for k, (mu, nu, title) in enumerate(PAIRS):
        w1, _, res = subordination(half, mu, nu, 1 - 1e-6)
        f = 1 + 2 * psi(w1, mu).real
        rise = float(np.max(np.diff(f)) / f.max())
        require(res < 1e-9, "subordination did not converge")
        require(rise < 1e-7, "free product density is not non-increasing")
        # moments of the computed density against the free product formulas
        a1, a2 = moment(1, mu), moment(2, mu)
        b1, b2 = moment(1, nu), moment(2, nu)
        want = [a1 * b1, a2 * b1 ** 2 + a1 ** 2 * b2 - a1 ** 2 * b1 ** 2]
        grid = np.linspace(0, np.pi, 2401)
        mid = (grid[1:] + grid[:-1]) / 2
        wm, _, _ = subordination(mid, mu, nu, 1 - 1e-6)
        fm = 1 + 2 * psi(wm, mu).real
        got = [float(np.sum(fm * np.cos(n * mid)) * (mid[1] - mid[0]) / np.pi) for n in (1, 2)]
        err = max(abs(g - w) for g, w in zip(got, want))
        require(err < 2e-3, "moments differ")
        ax = axes[k]
        ax.plot(full, np.concatenate([f[::-1], f]), color=BLUE, label="free product")
        cl = classical(full, mu, nu)
        ax.plot(full, cl, color=ORANGE, ls="--", label="independent product")
        ax.plot(full, step_density(full, mu), color=GRAY, lw=0.8, ls=":", label=r"$\mu$")
        ax.set_title(title)
        ax.set_ylim(0, None)
        theta_axis(ax)
        ax.set_xlabel(r"$\theta$")
        clean(ax)
        values["pair%d_residual" % (k + 1)] = float("%.1e" % res)
        values["pair%d_largest_relative_increase" % (k + 1)] = float("%.1e" % rise)
        values["pair%d_moment_error" % (k + 1)] = float("%.1e" % err)
        values["pair%d_density_at_0" % (k + 1)] = round(float(f[0]), 5)
        values["pair%d_density_at_pi" % (k + 1)] = round(float(f[-1]), 5)
    axes[0].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_free_products")
    record("fig_free_products", values)


if __name__ == "__main__":
    main()
