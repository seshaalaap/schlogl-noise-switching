"""
Schlogl model: first result.

The Schlogl model is a set of 4 chemical reactions with ONE tracked molecule, X.
(A and B are raw materials held at fixed amounts.)

  R1: A + 2X -> 3X    (X helps make more X)
  R2: 3X -> A + 2X    (crowds of X break down)
  R3: B -> X          (X made from B at a steady rate)
  R4: X -> B          (each X breaks down on its own)

Because every reaction changes X by exactly +1 or -1, the whole system is like
the "party": X goes up by one (an "arrival") or down by one (a "departure").

What this script does:
  1. Finds the deterministic steady states (where arrivals = departures,
     using the ordinary rate equation).
  2. Computes the exact long-run distribution of X (two humps = two states).
  3. Computes the exact mean switching time, for many system sizes.
  4. Checks one of those exact answers against 300 Gillespie simulations.
  5. Saves a plot: switching time vs system size.

Definition used throughout:
  SWITCHING TIME = mean time to go from the low peak of the distribution
  to the high peak of the distribution, for the first time.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Parameters (a standard set from the stochastic-simulation literature)
# ---------------------------------------------------------------------------
C1, C2, C3, C4 = 3e-7, 1e-4, 1e-3, 3.5
A0, B0 = 1e5, 2e5

# "scale" = system size. Smaller scale = smaller volume = fewer molecules.
# Molecule numbers of A and B shrink with scale; the rate constants of
# reactions needing 2 or 3 molecules to meet are boosted to compensate,
# so the steady states (in concentration) stay the same.


def rates(scale):
    """Return two functions: birth(n) = rate X goes up by 1,
    death(n) = rate X goes down by 1, when there are n molecules of X."""
    def birth(n):
        # R1 (needs a pair of X: n(n-1)/2 pairs) + R3 (steady supply)
        return C1 / scale**2 * (A0 * scale) * n * (n - 1) / 2 + C3 * (B0 * scale)

    def death(n):
        # R2 (needs a triple of X: n(n-1)(n-2)/6 triples) + R4 (each X alone)
        return C2 / scale**2 * n * (n - 1) * (n - 2) / 6 + C4 * n

    return birth, death


# ---------------------------------------------------------------------------
# 1. Deterministic steady states (the ordinary rate equation)
# ---------------------------------------------------------------------------
def deterministic_steady_states(scale):
    """The rate equation treats X as a smooth number x, not a count, so pairs
    become x^2/2 and triples x^3/6. Steady states are roots of the cubic
        dx/dt = (C1*A0/scale) x^2/2 - (C2/scale^2) x^3/6 + C3*B0*scale - C4 x = 0
    """
    coeffs = [-C2 / scale**2 / 6,      # x^3
              C1 * A0 / scale / 2,     # x^2
              -C4,                     # x^1
              C3 * B0 * scale]         # x^0
    roots = np.roots(coeffs)
    real = roots[np.abs(roots.imag) < 1e-9].real
    return np.sort(real)


# ---------------------------------------------------------------------------
# 2. Exact long-run (stationary) distribution
# ---------------------------------------------------------------------------
def stationary(birth, death, nmax):
    """Detailed balance: in the long run, the flow n -> n+1 equals n+1 -> n:
        birth(n) * P(n) = death(n+1) * P(n+1)
    so each P(n+1) follows from P(n). Work in logs to avoid huge/tiny numbers."""
    logp = np.zeros(nmax + 1)
    for n in range(1, nmax + 1):
        logp[n] = logp[n - 1] + np.log(birth(n - 1)) - np.log(death(n))
    p = np.exp(logp - logp.max())
    return p / p.sum()


def find_peaks(p):
    """Positions where P(n) is higher than both neighbours."""
    return [i for i in range(1, len(p) - 1) if p[i] > p[i - 1] and p[i] > p[i + 1]]


# ---------------------------------------------------------------------------
# 3. Exact mean switching time (mean first-passage time, upward)
# ---------------------------------------------------------------------------
def mean_switch_time(birth, p, n_from, n_to):
    """Mean time to first climb from n_from to n_to.
    Time to climb one step k -> k+1 is (P(0)+...+P(k)) / (birth(k) * P(k));
    the total is the sum of those single steps. (Derivation: your homework!)"""
    cum = np.cumsum(p)
    return sum(cum[k] / (birth(k) * p[k]) for k in range(n_from, n_to))


# ---------------------------------------------------------------------------
# 4. Gillespie simulation (the "party" recipe)
# ---------------------------------------------------------------------------
def gillespie_switch_time(birth, death, n_from, n_to, rng):
    """Play out the reactions one random event at a time until X reaches n_to.
    Each step asks: WHEN is the next event? and WHICH event is it?"""
    t, n = 0.0, n_from
    while n < n_to:
        up, down = birth(n), death(n)
        total = up + down
        t += rng.exponential(1 / total)          # WHEN: random wait, mean 1/total
        n += 1 if rng.random() < up / total else -1   # WHICH: weighted coin
    return t


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    scales = np.round(np.arange(0.15, 1.001, 0.05), 2)
    exact_times = []

    print("scale | ODE steady states      | distribution peaks | switching time")
    for scale in scales:
        birth, death = rates(scale)
        nmax = int(1200 * scale) + 50
        ss = deterministic_steady_states(scale)
        p = stationary(birth, death, nmax)
        lo, hi = find_peaks(p)[:2]
        T = mean_switch_time(birth, p, lo, hi)
        exact_times.append(T)
        print(f"{scale:5.2f} | {np.array2string(ss, precision=1):22s} | "
              f"{lo:4d}, {hi:4d}        | {T:12,.1f}")

    # Check the exact formula against simulation at one size
    check_scale, n_runs = 0.25, 300
    birth, death = rates(check_scale)
    p = stationary(birth, death, int(1200 * check_scale) + 50)
    lo, hi = find_peaks(p)[:2]
    exact = mean_switch_time(birth, p, lo, hi)
    rng = np.random.default_rng(1)
    sims = np.array([gillespie_switch_time(birth, death, lo, hi, rng)
                     for _ in range(n_runs)])
    ci = 1.96 * sims.std(ddof=1) / np.sqrt(n_runs)   # 95% confidence interval
    print(f"\nScale {check_scale}: exact {exact:.1f}; "
          f"Gillespie ({n_runs} runs) {sims.mean():.1f} +/- {ci:.1f} (95% CI)")

    # Plot: switching time vs system size, log scale on the time axis
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(scales, exact_times, color="#2a78d6", lw=2, marker="o", ms=5,
            label="Exact (master equation)")
    ax.errorbar([check_scale], [sims.mean()], yerr=[ci], fmt="s", ms=8,
                color="#eb6834", capsize=4, lw=1.5,
                label=f"Gillespie, {n_runs} runs (95% CI)")
    ax.set_yscale("log")
    ax.set_xlabel("System size (scale)")
    ax.set_ylabel("Mean switching time, low → high (log scale)")
    ax.set_title("Schlögl model: bigger systems switch far more rarely")
    ax.grid(True, which="major", color="#e5e4e0", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("switching_time_vs_size.png", dpi=150)
    print("Saved plot: switching_time_vs_size.png")
