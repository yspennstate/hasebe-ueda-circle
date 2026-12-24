"""Densities of free convolution powers (Corollary 4.1)."""
import numpy as np

from common import (AQUA, BLUE, EXAMPLE, GRAY, ORANGE, VIOLET, arc, clean, moment, plt, psi,
                    record, require, save, step_density, theta_axis, zeta)

POWERS = [(1.5, BLUE, "-"), (2.0, ORANGE, "--"), (4.0, AQUA, "-."), (8.0, VIOLET, (0, (1, 1)))]
LAWS = [(arc(np.pi / 3), r"$\mu=\mu_{\pi/3}$"), (EXAMPLE, r"the three-arc law")]


def main():
    half = np.linspace(0, np.pi, 2401)[1:-1]
    full = np.concatenate([-half[::-1], half])
    mid = (np.linspace(0, np.pi, 2401)[1:] + np.linspace(0, np.pi, 2401)[:-1]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharex=True)
    values = {}
    for k, (law, title) in enumerate(LAWS):
        ax = axes[k]
        ax.plot(full, step_density(full, law), color=GRAY, lw=0.9, ls=":", label=r"$p=1$")
        for p, col, st in POWERS:
            w, res = zeta(half, law, p, 1 - 1e-6)
            f = 1 + 2 * psi(w, law).real
            require(res < 1e-9, "fixed point did not converge")
            rise = float(np.max(np.diff(f)) / f.max())
            require(rise < 1e-7, "power density is not non-increasing")
            fm = 1 + 2 * psi(zeta(mid, law, p, 1 - 1e-6)[0], law).real
            got = [float(np.sum(fm * np.cos(n * mid)) * (mid[1] - mid[0]) / np.pi) for n in (1, 2)]
            m1, m2 = moment(1, law), moment(2, law)
            want = [m1 ** p, m1 ** (2 * p) + p * m1 ** (2 * p - 2) * (m2 - m1 ** 2)]
            err = max(abs(g - h) for g, h in zip(got, want))
            require(err < 2e-3, "moments of the power differ")
            ax.plot(full, np.concatenate([f[::-1], f]), color=col, ls=st, label=r"$p=%g$" % p)
            key = "law%d_p%g_" % (k + 1, p)
            values[key + "largest_relative_increase"] = float("%.1e" % rise)
            values[key + "moment_error"] = float("%.1e" % err)
        ax.set_title(title)
        ax.set_ylim(0, None)
        theta_axis(ax)
        ax.set_xlabel(r"$\theta$")
        clean(ax)
    axes[0].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig_free_powers")
    record("fig_free_powers", values)


if __name__ == "__main__":
    main()
