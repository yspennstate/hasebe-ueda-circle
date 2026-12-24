"""The sign of J on the upper half disc (Theorem H), and a law outside the class."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from common import BLACK, BLUE, EXAMPLE, J_terms, RED, plt, record, require, save

ALPHA = 1.0


def two_point(z):
    """J terms for the mean of the point masses at exp(+-i alpha), not unimodal."""
    e = np.exp(1j * ALPHA)
    p = 0.5 * (z * e / (1 - z * e) + z / e / (1 - z / e))
    s = 0.5 * (z * e / (1 - z * e) ** 2 + z / e / (1 - z / e) ** 2)
    lam = np.log(np.abs(z)) / np.log(np.abs(p / (1 + p)))
    return lam * (1 / (p * (1 + p))).imag, -(1 / s).imag


def normalised(a, b):
    return (a + b) / (np.abs(a) + np.abs(b))


def main():
    r = np.linspace(0.004, 0.996, 500)
    th = np.linspace(0.004, np.pi - 0.004, 700)
    R, TH = np.meshgrid(r, th)
    Z = R * np.exp(1j * TH)
    good = normalised(*J_terms(Z, EXAMPLE))
    bad = normalised(*two_point(Z))
    require(good.min() > 0, "J takes a non-positive value for the unimodal law")
    require(bad.min() < -0.1, "the control has no negative region")
    cmap = LinearSegmentedColormap.from_list("sign", [RED, "#f0efec", BLUE])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.95))
    titles = [r"the three-arc law", r"$\frac{1}{2}(\delta_{e^{i}}+\delta_{e^{-i}})$"]
    X, Y = Z.real, Z.imag
    for ax, val, title in zip(axes, (good, bad), titles):
        m = ax.pcolormesh(X, Y, val, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
        t = np.linspace(0, np.pi, 300)
        ax.plot(np.cos(t), np.sin(t), color=BLACK, lw=0.8)
        ax.plot([-1, 1], [0, 0], color=BLACK, lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlim(-1.03, 1.03)
        ax.set_ylim(-0.02, 1.03)
        ax.axis("off")
        ax.set_title(title, pad=3)
    axes[1].contour(X, Y, bad, levels=[0.0], colors=BLACK, linewidths=1.0)
    bar = fig.colorbar(m, ax=axes, fraction=0.025, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.outline.set_linewidth(0.5)
    save(fig, "fig_J_sign", dpi=300)
    record("fig_J_sign", {
        "least_normalised_value_unimodal": float("%.3e" % good.min()),
        "least_normalised_value_two_point": round(float(bad.min()), 4),
        "share_of_grid_negative_two_point": round(float((bad < 0).mean()), 4),
    })


if __name__ == "__main__":
    main()
