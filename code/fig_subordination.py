"""Subordination functions and the additivity of J (proof of Theorem 1.1)."""
import numpy as np

from common import (AQUA, BLACK, BLUE, EXAMPLE, J, ORANGE, arc, clean, plt, psi, record,
                    require, save, subordination, theta_axis)

MU, NU = EXAMPLE, arc(np.pi / 3)
CIRCLES = [0.3, 0.6, 0.85, 0.97]
RAYS = [k * np.pi / 8 for k in range(1, 8)]


def grid_images():
    """Image of a polar grid of the upper half disc under omega_1 and omega_2."""
    out = []
    check = [0.0, -1e9]
    for r in CIRCLES:
        th = np.linspace(1e-4, np.pi - 1e-4, 500)
        w1, w2, res = subordination(th, MU, NU, r)
        out.append(("circle", r * np.exp(1j * th), w1, w2))
        check[0] = max(check[0], res)
        check[1] = max(check[1], float(np.max(np.maximum(np.abs(w1), np.abs(w2)) - r)))
        require(w1.imag.min() > 0 and w2.imag.min() > 0, "image leaves the upper half disc")
    for t in RAYS:
        radii = np.linspace(0.005, 0.97, 200)
        pts = [subordination(np.array([t]), MU, NU, r)[:2] for r in radii]
        w1 = np.array([p[0][0] for p in pts])
        w2 = np.array([p[1][0] for p in pts])
        out.append(("ray", radii * np.exp(1j * t), w1, w2))
        require(w1.imag.min() > 0 and w2.imag.min() > 0, "image leaves the upper half disc")
    require(check[0] < 1e-10, "subordination did not converge")
    require(check[1] <= 1e-12, "|omega_j| exceeds |z|")
    return out


def draw_maps():
    curves = grid_images()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.35))
    titles = [r"$z\in\mathbb{D}^+$", r"$\omega_1(z)$", r"$\omega_2(z)$"]
    colours = [BLACK, BLUE, ORANGE]
    t = np.linspace(0, np.pi, 300)
    for k, ax in enumerate(axes):
        ax.plot(np.cos(t), np.sin(t), color=BLACK, lw=0.7)
        ax.plot([-1, 1], [0, 0], color=BLACK, lw=0.7)
        for kind, z, w1, w2 in curves:
            w = (z, w1, w2)[k]
            ax.plot(w.real, w.imag, color=colours[k], lw=0.9 if kind == "circle" else 0.5)
        ax.set_aspect("equal")
        ax.set_xlim(-1.04, 1.04)
        ax.set_ylim(-0.03, 1.04)
        ax.axis("off")
        ax.set_title(titles[k], pad=2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_subordination_maps")


def draw_additivity():
    th = np.linspace(0.004, np.pi - 0.004, 700)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
    values = {}
    for ax, r in zip(axes, (0.6, 0.95)):
        w1, w2, res = subordination(th, MU, NU, r)
        h = 1e-5
        plus = subordination(th + h, MU, NU, r)[0]
        minus = subordination(th - h, MU, NU, r)[0]
        # J of the product from its own transform: S = -i d psi / d theta
        p = psi(w1, MU)
        s = (psi(plus, MU) - psi(minus, MU)) / (2j * h)
        lam = np.log(r) / np.log(np.abs(p / (1 + p)))
        direct = lam * (1 / (p * (1 + p))).imag - (1 / s).imag
        j1, j2 = J(w1, MU), J(w2, NU)
        err = float(np.max(np.abs(direct - j1 - j2) / np.abs(direct)))
        require(err < 1e-5, "J of the product differs from the sum")
        require(j1.min() > 0 and j2.min() > 0, "a factor has J <= 0")
        values["r%g_largest_relative_difference" % r] = float("%.1e" % err)
        values["r%g_least_J_of_product" % r] = float("%.3e" % direct.min())
        ax.plot(th, direct, color=BLUE, lw=2.6, alpha=0.45, label=r"$J$ of $\mu\boxtimes\nu$ at $z$")
        ax.plot(th, j1 + j2, color=BLACK, lw=0.9, ls="--", label=r"sum of the two terms")
        ax.plot(th, j1, color=ORANGE, lw=1.0, label=r"$J$ of $\mu$ at $\omega_1(z)$")
        ax.plot(th, j2, color=AQUA, lw=1.0, label=r"$J$ of $\nu$ at $\omega_2(z)$")
        ax.set_yscale("log")
        ax.set_title(r"$|z|=%g$" % r)
        ax.set_xlabel(r"$\theta=\arg z$")
        theta_axis(ax, half=True)
        clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, "fig_J_additivity")
    record("fig_J_additivity", values)


if __name__ == "__main__":
    draw_maps()
    draw_additivity()
