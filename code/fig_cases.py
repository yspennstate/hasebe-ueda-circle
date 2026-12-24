"""The functions of the case e^2 > t(1-t) in the proof of the dual inequality."""
import numpy as np

from common import AQUA, BLACK, BLUE, GRAY, ORANGE, VIOLET, clean, plt, record, require, save

COLOURS = [BLUE, ORANGE, AQUA, VIOLET]
STYLES = ["-", "--", "-.", (0, (1, 1))]


def Delta(u, t, beta):
    return 1 - 2 * t + 2 * u - beta - (1 + beta) * (u ** 2 - t) / (3 * (beta ** 2 - t))


def G(beta, t):
    e0 = np.sqrt(t * (1 - t))
    return (1 - beta + 2 * e0) * (beta ** 2 - t) - 2 * t * e0 / 3 * (1 + beta)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.1))
    values = {}

    ax = axes[0, 0]
    least = []
    for (t, beta), col, st in zip([(0.05, 0.5), (0.1, 0.75), (0.25, 0.85), (0.4, 0.95)],
                                  COLOURS, STYLES):
        u0 = t + np.sqrt(t * (1 - t))
        require(u0 <= beta, "u0 exceeds beta")
        u = np.linspace(u0, beta, 400)
        d = Delta(u, t, beta)
        require(d.min() > 0 and np.max(np.diff(d, 2)) <= 1e-12, "Delta not positive and concave")
        ax.plot(u, d, color=col, ls=st, label=r"$t=%g,\ \beta=%g$" % (t, beta))
        ax.plot([u0, beta], [d[0], d[-1]], "o", color=col, ms=3)
        least.append(d.min())
    values["least_Delta"] = round(float(min(least)), 5)
    ax.set_xlabel(r"$u$")
    ax.set_title(r"case (a): $\Delta(u)$ on $[u_0,\beta]$")
    ax.set_ylim(0, None)
    ax.legend(loc="lower center", fontsize=7)

    ax = axes[0, 1]
    least = []
    for t, col, st in zip([0.05, 0.15, 0.3, 0.45], COLOURS, STYLES):
        u0 = t + np.sqrt(t * (1 - t))
        b = np.linspace(u0, 1, 600)
        g = G(b, t)
        require(g.min() > 0, "G not positive")
        ax.plot(b, g, color=col, ls=st, label=r"$t=%g$" % t)
        switch = (1 + 2 * np.sqrt(t * (1 - t))) / 3
        if u0 < switch:
            ax.plot([switch], [G(switch, t)], "|", color=col, ms=9, mew=1.3)
        least.append(g.min())
    values["least_G"] = float("%.3e" % min(least))
    ax.set_xlabel(r"$\beta$")
    ax.set_title(r"case (a): $G(\beta)$ on $[u_0,1]$")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1, 0]
    t = np.linspace(0, 1, 800)
    ten = 10 / 27
    ax.plot(t, 1 - 2 * t, color=BLUE, label=r"$1-2t$")
    ax.plot(t, np.sqrt(t * (1 - t)), color=ORANGE, ls="--", label=r"$\sqrt{t(1-t)}$")
    ax.axhline(ten, color=BLACK, lw=0.8, ls=":", label=r"$10/27$")
    for x in (0.17, 0.7):
        ax.axvline(x, color=GRAY, lw=0.7)
    require((1 - 2 * 0.17) > ten and np.sqrt(0.17 * 0.83) > ten and np.sqrt(0.7 * 0.3) > ten,
            "lower bound for Lambda does not exceed 10/27")
    values["sqrt_t_1_minus_t_at_0.17_minus_10_27"] = round(float(np.sqrt(0.17 * 0.83) - ten), 5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.8)
    ax.set_xticks([0, 0.17, 0.5, 0.7, 1])
    ax.set_xlabel(r"$t$")
    ax.set_title(r"case (b): lower bounds for $\Lambda$ and $10/27$")
    ax.legend(loc="upper right", fontsize=7)

    ax = axes[1, 1]
    t = np.linspace(0.5, 0.9, 400)
    y = 2 * t * np.sqrt(t / (1 - t))
    ax.plot(t, y, color=BLUE, label=r"$2t\sqrt{t/(1-t)}$")
    ax.axhline(2, color=BLACK, lw=0.8, ls=":", label=r"$2$")
    ax.axvline(0.7, color=GRAY, lw=0.7)
    require(2 * 0.7 * np.sqrt(0.7 / 0.3) > 2, "Y bound at 0.7")
    values["Y_bound_at_0.7"] = round(float(2 * 0.7 * np.sqrt(0.7 / 0.3)), 5)
    ax.set_xlim(0.5, 0.9)
    ax.set_ylim(0, 5)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel(r"$t$")
    ax.set_title(r"case (b): lower bound for $Y$, used for $t\geq 0.7$")
    ax.legend(loc="upper left", fontsize=7)

    for ax in axes.flat:
        clean(ax)
    fig.tight_layout()
    save(fig, "fig_case_analysis")
    record("fig_case_analysis", values)


if __name__ == "__main__":
    main()
