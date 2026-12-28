"""
Chemical Langevin equation (CLE) for the Schlogl model.

Idea: in a short time dt, reaction j fires a Poisson number of times with
mean a_j*dt (tau-leaping). If that mean is large, the Poisson count looks like
a bell curve (normal distribution) with mean a_j*dt and variance a_j*dt.
Replacing the counts with bell-curve noise gives a smooth random equation:

    dX = f(X) dt + sqrt(g(X)) dW
    f(X) = a1 - a2 + a3 - a4     (drift: the ordinary rate law)
    g(X) = a1 + a2 + a3 + a4     (noise strength: every reaction adds noise)

dW is a tiny random kick with mean 0 and variance dt.

Two separate questions:
  1. Is the CLE itself a good model of the real (master equation) system?
     -> compare the CLE's EXACT switching time with the master equation's.
  2. Does our simulation solve the CLE correctly?
     -> compare Euler-Maruyama simulations with the CLE's exact switching time.
"""
import math
import random
import numpy as np

C1, C2, C3, C4 = 3e-7, 1e-4, 1e-3, 3.5
A0, B0 = 1e5, 2e5


def propensities(x, scale):
    """Same rates as before, but x can now be any real number, not just a count."""
    c1, c2 = C1 / scale**2, C2 / scale**2
    A, B = A0 * scale, B0 * scale
    a1 = c1 * A * x * (x - 1) / 2
    a2 = c2 * x * (x - 1) * (x - 2) / 6
    a3 = C3 * B
    a4 = C4 * x
    return max(a1, 0), max(a2, 0), a3, max(a4, 0)   # rates can't be negative


def drift_and_noise(x, scale):
    a1, a2, a3, a4 = propensities(x, scale)
    return a1 - a2 + a3 - a4, a1 + a2 + a3 + a4


# ---------------------------------------------------------------------------
# 1. Exact switching time OF THE CLE (no simulation needed, 1D formula)
# ---------------------------------------------------------------------------
def cle_exact_switch_time(scale, x_from, x_to, points=200001):
    """Mean time for dX = f dt + sqrt(g) dW to first reach x_to from x_from,
    with X bouncing off 0. Formula (derivation for later):
        T = integral from x_from to x_to of  e^{-Phi(y)} * [integral from 0 to y of 2 e^{Phi(z)} / g(z) dz] dy
        where Phi(x) = integral of 2 f / g.
    Computed numerically on a fine grid."""
    x = np.linspace(0, x_to, points)
    f, g = np.array([drift_and_noise(xi, scale) for xi in x]).T
    dx = x[1] - x[0]

    def cumulative(y):                       # running integral (trapezoid rule)
        return np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * dx)])

    phi = cumulative(2 * f / g)
    inner = cumulative(2 * np.exp(phi - phi.max()) / g)
    outer = np.exp(-(phi - phi.max())) * inner
    T_all = cumulative(outer)
    i_from = int(round(x_from / dx))
    return T_all[-1] - T_all[i_from]


# ---------------------------------------------------------------------------
# 2. Simulating the CLE with Euler-Maruyama
# ---------------------------------------------------------------------------
def euler_maruyama_switch_time(scale, x_from, x_to, dt, rng):
    """Step forward by dt: x += f*dt + sqrt(g*dt) * (standard normal number)."""
    x, t = float(x_from), 0.0
    sq = math.sqrt(dt)
    while x < x_to:
        f, g = drift_and_noise(x, scale)
        x += f * dt + math.sqrt(g) * sq * rng.gauss(0, 1)
        if x < 0:
            x = -x                            # bounce off zero
        t += dt
    return t


# Exact master-equation switching times from schlogl_preview.py (peak to peak)
MASTER = {0.25: (19, 137, 129.6), 0.5: (40, 279, 926.7),
          0.75: (61, 421, 6780.2), 1.0: (82, 563, 50307.9)}

if __name__ == "__main__":
    # Question 1: is the CLE a good model? (exact vs exact, all sizes)
    print("Question 1: CLE vs the real system (both exact, no simulation)")
    print("scale | master equation | CLE exact | CLE error")
    for scale, (lo, hi, T_master) in MASTER.items():
        T_cle = cle_exact_switch_time(scale, lo, hi)
        print(f"{scale:5.2f} | {T_master:15,.1f} | {T_cle:9,.1f} | "
              f"{100 * (T_cle / T_master - 1):+.0f}%")

    # Question 2: does Euler-Maruyama solve the CLE correctly? (scale 0.25)
    scale, (lo, hi, _) = 0.25, MASTER[0.25]
    T_cle = cle_exact_switch_time(scale, lo, hi)
    print(f"\nQuestion 2: Euler-Maruyama vs CLE exact ({T_cle:.1f}), scale 0.25, 300 runs")
    for dt in (0.1, 0.03, 0.01):
        rng = random.Random(1)
        times = np.array([euler_maruyama_switch_time(scale, lo, hi, dt, rng)
                          for _ in range(300)])
        ci = 1.96 * times.std(ddof=1) / np.sqrt(len(times))
        print(f"  dt = {dt:5.2f}: {times.mean():6.1f} +/- {ci:4.1f}")
