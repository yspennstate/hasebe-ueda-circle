"""The two sides of the inequality of Proposition 3.2 for arc mixtures."""
import numpy as np

from common import AQUA, BLACK, BLUE, EXAMPLE, ORANGE, VIOLET, clean, plt, record, require, save, theta_axis


def sides(theta, law):
    theta = theta[:, None]
    a = np.array([x for x, _ in law])[None, :]
    m = np.array([w for _, w in law])[None, :]
    r = 1 / (2 * np.cos(theta) - 2 * np.cos(a))
    v_a = np.log(np.abs(np.sin((a + theta) / 2) / np.sin((a - theta) / 2))) / (2 * a)
    rho_a = np.where(a < theta, -0.5, (np.pi - a) / (2 * a))
    c = np.where(a >= np.pi - 1e-12, 0.0, np.sin(a) / a)
    v = (m * v_a).sum(1)
    rho = (m * rho_a).sum(1)
    left = (rho ** 2 + v ** 2) / v
    right = (m * c * r).sum(1) ** 2 / (m * c * r ** 2).sum(1) / np.sin(theta[:, 0])
    return left, right


def grid(law):
    """theta in (0, pi) away from the arc end points, in pieces."""
    cuts = [0.0] + sorted(a for a, _ in law if a < np.pi - 1e-12) + [np.pi]
    return [np.linspace(lo, hi, 1500)[1:-1] for lo, hi in zip(cuts[:-1], cuts[1:])]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35))
    values = {}
    for k, th in enumerate(grid(EXAMPLE)):
        left, right = sides(th, EXAMPLE)
        axes[0].plot(th, left, color=BLUE, label="left side" if k == 0 else None)
        axes[0].plot(th, right, color=ORANGE, ls="--", label="right side" if k == 0 else None)
    axes[0].set_yscale("log")
    axes[0].set_title("the three-arc law")
    axes[0].legend(loc="upper center")
    laws = [(EXAMPLE, "three-arc law", BLUE, "-"),
            ([(np.pi / 4, 1.0)], r"$\mu_{\pi/4}$", ORANGE, "--"),
            ([(np.pi / 2, 1.0)], r"$\mu_{\pi/2}$", AQUA, "-."),
            ([(3 * np.pi / 4, 1.0)], r"$\mu_{3\pi/4}$", VIOLET, (0, (1, 1)))]
    for law, label, colour, style in laws:
        least = np.inf
        for k, th in enumerate(grid(law)):
            left, right = sides(th, law)
            ratio = left / right
            least = min(least, ratio.min())
            axes[1].plot(th, ratio, color=colour, ls=style, label=label if k == 0 else None)
        require(least > 1, "the inequality of Proposition 3.2 fails")
        key = "least_ratio_" + ("example" if law is EXAMPLE else "arc_%.4f" % law[0][0])
        values[key] = round(float(least), 5)
    axes[1].axhline(1, color=BLACK, lw=0.8, ls=":")
    axes[1].set_ylim(0.8, 4.0)
    axes[1].set_title("left side divided by right side")
    for ax in axes:
        theta_axis(ax, half=True)
        ax.set_xlabel(r"$\theta$")
        clean(ax)
    fig.tight_layout()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig_boundary_inequality")
    record("fig_boundary_inequality", values)


if __name__ == "__main__":
    main()
