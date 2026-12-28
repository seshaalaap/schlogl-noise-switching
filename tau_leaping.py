"""
Tau-leaping: a faster, approximate version of the Gillespie simulator.

Gillespie plays out EVERY reaction, one at a time.
Tau-leaping jumps forward a fixed time step tau and asks:
  "How many times did each reaction fire during this step?"

If the rates hardly change during the step, the number of times reaction j
fires is a Poisson random number with mean (rate_j * tau).
(Derivation for you: why Poisson? Think of tau as many tiny time slices,
each with a tiny chance of a reaction.)

Small tau -> accurate but slow (close to Gillespie).
Big tau   -> fast but less accurate.

Known problem: in one big step, more molecules can be removed than exist,
so a count goes NEGATIVE. Here, if that happens we throw the step away and
retry with half the step size, and count how often it happened.

Same inputs as gillespie.py: initial state, changes (stoichiometry), propensities.
"""
import time as clock
import numpy as np


def tau_leap(state, changes, propensities, tau, stop, rng):
    """Run ONE simulation with fixed step tau until stop(t, state) is True.
    Returns (final time, final state, number of steps, number of negative retries)."""
    state = np.array(state, dtype=np.int64)
    changes = np.array(changes, dtype=np.int64)      # shape: (reactions, species)
    t, steps, retries = 0.0, 0, 0
    while not stop(t, state):
        rates = np.array(propensities(state), dtype=float)
        h = tau
        while True:
            fires = rng.poisson(rates * h)           # how many times each reaction fired
            new_state = state + fires @ changes      # add up all the changes
            if (new_state >= 0).all():
                break
            retries += 1                             # went negative: retry smaller
            h /= 2
        state = new_state
        t += h
        steps += 1
    return t, state, steps, retries


# ---------------------------------------------------------------------------
# Test 1: birth-death. Exact: mean = variance = k/gamma = 20
# ---------------------------------------------------------------------------
def test_birth_death(tau=0.1, n_runs=2000, seed=1):
    k, gamma = 10.0, 0.5
    changes = [[+1], [-1]]
    propensities = lambda s: [k, gamma * s[0]]
    stop = lambda t, s: t >= 20.0
    rng = np.random.default_rng(seed)
    finals = np.array([tau_leap([0], changes, propensities, tau, stop, rng)[1][0]
                       for _ in range(n_runs)])
    print(f"Birth-death, tau={tau}, {n_runs} runs: mean {finals.mean():.2f}, "
          f"variance {finals.var(ddof=1):.2f} (exact: both 20)")


# ---------------------------------------------------------------------------
# Test 2: Schlogl switching time at scale 0.25, for several step sizes
# ---------------------------------------------------------------------------
def schlogl_system(scale=0.25):
    c1, c2, c3, c4 = 3e-7, 1e-4, 1e-3, 3.5
    A, B = 1e5 * scale, 2e5 * scale
    c1, c2 = c1 / scale**2, c2 / scale**2
    changes = [[+1], [-1], [+1], [-1]]

    def propensities(s):
        n = s[0]
        return [c1 * A * n * (n - 1) / 2,
                c2 * n * (n - 1) * (n - 2) / 6,
                c3 * B,
                c4 * n]
    return changes, propensities


def test_schlogl(taus=(0.01, 0.03, 0.1, 0.3, 1.0), n_runs=300, seed=1):
    changes, propensities = schlogl_system(0.25)
    low_peak, high_peak = 19, 137
    stop = lambda t, s: s[0] >= high_peak
    print(f"\nSchlogl scale 0.25, {n_runs} runs per step size (exact: 129.6)")
    print("   tau | switching time    | steps/run | negative retries | seconds")
    for tau in taus:
        rng = np.random.default_rng(seed)
        start = clock.time()
        out = [tau_leap([low_peak], changes, propensities, tau, stop, rng)
               for _ in range(n_runs)]
        secs = clock.time() - start
        times = np.array([o[0] for o in out])
        steps = np.mean([o[2] for o in out])
        retries = sum(o[3] for o in out)
        ci = 1.96 * times.std(ddof=1) / np.sqrt(n_runs)
        print(f"{tau:6.3f} | {times.mean():6.1f} +/- {ci:5.1f}  | {steps:9.0f} | "
              f"{retries:16d} | {secs:6.1f}")


if __name__ == "__main__":
    test_birth_death()
    test_schlogl()
