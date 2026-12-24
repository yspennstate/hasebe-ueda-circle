"""The two sides of the inequality (3.2) with the constant c of its proof."""
import numpy as np

from common import BLACK, BLUE, GRAY, ORANGE, clean, plt, record, require, save, theta_axis

CASES = [
    (np.pi / 3, 1.0, r"$\theta=\pi/3,\ q=1$", (-4.0, 2.0)),
    (np.pi / 3, -1.0, r"$\theta=\pi/3,\ q=-1$", (-3.0, 2.0)),
    (2 * np.pi / 3, 3.0, r"$\theta=2\pi/3,\ q=3$", (-6.0, 4.0)),
    (np.pi / 2, 0.25, r"$\theta=\pi/2,\ q=1/4$", (-0.6, 1.0)),
]


def constant(theta, q):
    """c of the proof, formula (3.6); q < 0 by the symmetry of the inequality."""
    if q < 0:
        return -constant(np.pi - theta, -q)
    t = np.sin(theta / 2) ** 2
    return (np.sqrt(t + q / 4) - t) / np.sqrt(t * (1 - t))


def sides(a, theta, q):
    c = constant(theta, q)
    r = 1 / (2 * np.cos(theta) - 2 * np.cos(a))
    v = np.log(np.abs(np.sin((a + theta) / 2) / np.sin((a - theta) / 2))) / (2 * a)
    rho = np.where(a < theta, -0.5, (np.pi - a) / (2 * a))
    ca = np.sin(a) / a
    left = (1 - c * c) * v + 2 * c * rho
    right = ca / np.sin(theta) * (2 * q * r - q * q * r * r)
    return left, right


def main():
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.7), sharex=True)
    values = {}
    for k, (ax, (theta, q, title, lim)) in enumerate(zip(axes.flat, CASES)):
        a = np.linspace(1e-4, np.pi, 40001)
        a = a[np.abs(a - theta) > 1e-4]
        left, right = sides(a, theta, q)
        inner = a < np.pi - 1e-6
        gap = (left - right)[inner]
        require(gap.min() > 0, "inequality fails")
        below, above = a < theta, a > theta
        for j, part in enumerate((below, above)):
            ax.plot(a[part], left[part], color=BLUE, label="left side" if j == 0 else None)
            ax.plot(a[part], right[part], color=ORANGE, ls="--",
                    label="right side" if j == 0 else None)
        ax.axvline(theta, color=GRAY, lw=0.7, ls=":")
        ax.axhline(0, color=BLACK, lw=0.4)
        ax.set_ylim(*lim)
        ax.set_title(title)
        theta_axis(ax, half=True)
        clean(ax)
        mid = (a > 0.01) & (a < np.pi - 0.01)
        values["case%d_c" % (k + 1)] = round(float(constant(theta, q)), 5)
        values["case%d_least_gap_for_a_in_0.01_to_pi-0.01" % (k + 1)] = float(
            "%.3e" % (left - right)[mid].min())
        values["case%d_value_of_both_sides_at_pi" % (k + 1)] = float("%.1e" % np.abs(left[-1]).max())
    for ax in axes[1]:
        ax.set_xlabel(r"$a$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "fig_dual_inequality")
    record("fig_dual_inequality", values)


if __name__ == "__main__":
    main()
