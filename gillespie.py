"""
A general Gillespie simulator: works for ANY set of reactions.

You describe a system with three things:
  1. initial state  - how many of each molecule you start with, e.g. [0]
  2. changes        - for each reaction, how it changes each molecule count
                      (this table is the "stoichiometry matrix")
  3. propensities   - a function: given the current counts, return how fast
                      each reaction is happening right now

Then the simulator repeats the "party recipe" over and over:
  WHEN  does the next reaction happen?  (random wait, exponential)
  WHICH reaction is it?                 (weighted random choice)
"""
import math
import random


def gillespie(state, changes, propensities, stop, rng=random):
    """Run ONE simulation (one "run") until stop(time, state) is True.

    state        : list of starting counts, e.g. [19]
    changes      : list of lists; changes[j] = how reaction j changes each count
    propensities : function(state) -> list of rates, one per reaction
    stop         : function(time, state) -> True when the run should end

    Returns (final time, final state, number of events).
    """
    state = list(state)          # copy, so we don't change the caller's list
    t = 0.0
    events = 0
    while not stop(t, state):
        rates = propensities(state)
        total = sum(rates)
        if total == 0:           # nothing can ever happen again
            break

        # WHEN: waiting time ~ Exponential(total), mean 1/total
        t += rng.expovariate(total)

        # WHICH: pick reaction j with probability rates[j] / total.
        # Imagine a ruler of length `total` cut into pieces of length rates[j];
        # throw a dart at the ruler and see which piece it lands in.
        dart = rng.random() * total
        j = 0
        running = rates[0]
        while running < dart:
            j += 1
            running += rates[j]

        # Apply reaction j's changes to every molecule count
        for i, change in enumerate(changes[j]):
            state[i] += change
        events += 1
    return t, state, events


# ---------------------------------------------------------------------------
# Test 1: birth-death ("the party"). Exact answer: Poisson, mean = var = k/gamma
# ---------------------------------------------------------------------------
def test_birth_death(n_runs=2000, seed=1):
    k, gamma = 10.0, 0.5
    changes = [[+1],   # reaction 0: nothing -> X   (arrival)
               [-1]]   # reaction 1: X -> nothing   (departure)

    def propensities(s):
        return [k, gamma * s[0]]

    def stop(t, s):
        return t >= 20.0   # 20 time units: long enough to forget the start

    rng = random.Random(seed)
    finals = [gillespie([0], changes, propensities, stop, rng)[1][0]
              for _ in range(n_runs)]
    mean = sum(finals) / n_runs
    var = sum((x - mean) ** 2 for x in finals) / (n_runs - 1)
    print(f"Birth-death, {n_runs} runs: mean {mean:.2f}, variance {var:.2f} "
          f"(exact: both {k / gamma:.0f})")


# ---------------------------------------------------------------------------
# Test 2: Schlogl. Must match the exact switching time from schlogl_preview.py
# ---------------------------------------------------------------------------
def test_schlogl(scale=0.25, n_runs=300, seed=1):
    c1, c2, c3, c4 = 3e-7, 1e-4, 1e-3, 3.5
    A, B = 1e5 * scale, 2e5 * scale
    c1, c2 = c1 / scale**2, c2 / scale**2       # same scaling as before

    changes = [[+1],   # R1: A + 2X -> 3X
               [-1],   # R2: 3X -> A + 2X
               [+1],   # R3: B -> X
               [-1]]   # R4: X -> B

    def propensities(s):
        n = s[0]
        return [c1 * A * n * (n - 1) / 2,           # pairs of X meet an A
                c2 * n * (n - 1) * (n - 2) / 6,     # triples of X meet
                c3 * B,                             # steady supply from B
                c4 * n]                             # each X on its own

    low_peak, high_peak = 19, 137                   # from schlogl_preview.py

    def stop(t, s):
        return s[0] >= high_peak

    rng = random.Random(seed)
    times = [gillespie([low_peak], changes, propensities, stop, rng)[0]
             for _ in range(n_runs)]
    mean = sum(times) / n_runs
    sd = math.sqrt(sum((x - mean) ** 2 for x in times) / (n_runs - 1))
    ci = 1.96 * sd / math.sqrt(n_runs)
    print(f"Schlogl scale {scale}, {n_runs} runs: switching time "
          f"{mean:.1f} +/- {ci:.1f} (exact: 129.6)")


if __name__ == "__main__":
    test_birth_death()
    test_schlogl()
