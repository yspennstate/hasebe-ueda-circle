"""Shared functions for the figure scripts.

A law is a list of pairs (a, weight): the mixture of the uniform laws on the arcs
|theta| <= a, as in formula (2.3) of the paper. a = 0 is the point mass at 1 and
a = pi is Haar measure.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, os.pardir, "figures")
DATA = os.path.join(HERE, os.pardir, "data")

BLUE, ORANGE, AQUA, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
GRAY = "#888888"
BLACK = "#191919"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# the three-arc law 0.3 mu_{pi/4} + 0.4 mu_{pi/2} + 0.3 mu_pi of the paper
EXAMPLE = [(np.pi / 4, 0.3), (np.pi / 2, 0.4), (np.pi, 0.3)]


def arc(a):
    return [(a, 1.0)]


def psi(z, law):
    """Moment transform, for |z| < 1."""
    z = np.asarray(z, dtype=complex)
    out = np.zeros_like(z)
    for a, w in law:
        if a == 0:
            out = out + w * z / (1 - z)
        elif a < np.pi - 1e-12:
            out = out + w * 1j / (2 * a) * (np.log(1 - z * np.exp(1j * a))
                                            - np.log(1 - z * np.exp(-1j * a)))
    return out


def S(z, law):
    """S(z) = z psi'(z), formula (2.4)."""
    z = np.asarray(z, dtype=complex)
    out = np.zeros_like(z)
    for a, w in law:
        c = 1.0 if a == 0 else np.sin(a) / a
        if a < np.pi - 1e-12:
            out = out + w * c * z / (1 - 2 * z * np.cos(a) + z * z)
    return out


def moment(k, law):
    """k-th moment of the mixture (k >= 1)."""
    return sum(w * (1.0 if a == 0 else np.sin(k * a) / (k * a)) for a, w in law)


def eta_over_z(w, law):
    """h(w) = eta(w)/w, with h(0) equal to the first moment."""
    w = np.asarray(w, dtype=complex)
    small = np.abs(w) < 1e-12
    ww = np.where(small, 1e-12, w)
    p = psi(ww, law)
    return np.where(small, moment(1, law), p / (1 + p) / ww)


def density(r, theta, law):
    """1 + 2 Re psi(r e^{i theta})."""
    return 1 + 2 * psi(r * np.exp(1j * theta), law).real


def step_density(theta, law):
    """Density of the mixture with respect to d theta / 2 pi (no point mass at 1)."""
    t = np.abs(np.asarray(theta, dtype=float))
    out = np.zeros_like(t)
    for a, w in law:
        out = out + w * np.pi / a * (t <= a)
    return out


def J_terms(z, law):
    """(lambda Im 1/(psi(1+psi)), -Im 1/S); their sum is J."""
    z = np.asarray(z, dtype=complex)
    p = psi(z, law)
    lam = np.log(np.abs(z)) / np.log(np.abs(p / (1 + p)))
    return lam * (1 / (p * (1 + p))).imag, -(1 / S(z, law)).imag


def J(z, law):
    a, b = J_terms(z, law)
    return a + b


def solve_fixed_point(z_of_r, g, start, radii, tol=1e-13):
    """Solve w = g(z, w) by Newton's method, continuing in the radius of z.

    z_of_r(r) returns the array of points z at radius r, g is analytic in w and
    the solution lies in the open unit disc.
    """
    w = np.array(start, dtype=complex)
    z = z_of_r(radii[0])
    for _ in range(300):
        w = g(z, w)
    for r in radii:
        z = z_of_r(r)
        for _ in range(60):
            res = w - g(z, w)
            if np.max(np.abs(res)) < tol:
                break
            d = 1e-7 * np.maximum(1 - np.abs(w), 1e-6)
            slope = 1 - (g(z, w + d) - g(z, w - d)) / (2 * d)
            step = res / slope
            new = w - step
            for _ in range(40):
                out = np.abs(new) >= 1 - 1e-12
                if not out.any():
                    break
                step = np.where(out, step / 2, step)
                new = w - step
            w = new
    residual = float(np.max(np.abs(w - g(z, w))))
    return w, residual


RADII = [0.5, 0.7, 0.85, 0.93, 0.97, 0.99, 0.997, 0.999, 0.9997, 0.9999, 0.99997,
         0.99999, 0.999997, 0.999999]


def subordination(theta, mu, nu, r):
    """omega_1, omega_2 for the free product of mu and nu at z = r e^{i theta}."""
    theta = np.asarray(theta, dtype=float)

    def g(z, w):
        return z * eta_over_z(z * eta_over_z(w, mu), nu)

    radii = [x for x in RADII if x < r] + [r]
    w1, res = solve_fixed_point(lambda s: s * np.exp(1j * theta), g,
                                radii[0] * np.exp(1j * theta) * moment(1, nu), radii)
    w2 = r * np.exp(1j * theta) * eta_over_z(w1, mu)
    return w1, w2, res


def zeta(theta, law, p, r):
    """The point zeta(z) of the free power p of law, z = r e^{i theta}."""
    theta = np.asarray(theta, dtype=float)

    def g(z, w):
        return z * np.exp((p - 1) * np.log(eta_over_z(w, law)))

    radii = [x for x in RADII if x < r] + [r]
    return solve_fixed_point(lambda s: s * np.exp(1j * theta), g,
                             radii[0] * np.exp(1j * theta) * moment(1, law) ** (p - 1), radii)


def theta_axis(ax, half=False):
    if half:
        ax.set_xlim(0, np.pi)
        ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
        ax.set_xticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    else:
        ax.set_xlim(-np.pi, np.pi)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, name, dpi=200):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name + ".pdf"), dpi=dpi, metadata={"CreationDate": None})
    plt.close(fig)


def record(name, values):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name + ".json"), "w", newline="\n") as fh:
        json.dump(values, fh, indent=1, sort_keys=True)
        fh.write("\n")
    for k, v in sorted(values.items()):
        print(name, k, v)


def require(ok, message):
    if not ok:
        raise SystemExit("check failed: " + message)
