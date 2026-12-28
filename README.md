# Noise-Induced Switching in the Schlögl Model

A semester project (December 2026 – ongoing) on what happens to a chemical reaction
when there are too few molecules for ordinary rate laws to hold, and on which
simulation methods can be trusted to predict it.

## The question

The **Schlögl model** is a set of four reactions with two stable states (low X and high X):

```
A + 2X -> 3X      3X -> A + 2X      B -> X      X -> B
```

The ordinary rate law says the system stays in whichever state it starts in.
With few molecules, random reaction events occasionally push it over to the
other state. This project measures how often that happens, and benchmarks fast
approximate simulation methods against exact answers.

**Switching time** = mean time to go from the low peak to the high peak of the
long-run distribution, for the first time.

## Results so far

### 1. Switching time grows exponentially with system size

![Switching time vs system size](switching_time_vs_size.png)

The exact switching time (from the master equation) grows from about 57 to about
50,000 time units as the system size goes from 0.15 to 1.0, a straight line on a
log scale. Bigger systems have smaller relative fluctuations, so a switch needs a
much rarer run of luck.

### 2. A general stochastic simulator, validated against exact answers

`gillespie.py` simulates any reaction network from three inputs: initial counts,
the stoichiometry matrix, and the propensity (rate) function.

| Test | Exact | Simulated |
|---|---|---|
| Birth–death: mean (2,000 runs) | 20 | 20.03 |
| Birth–death: variance | 20 | 20.51 |
| Schlögl switching time, scale 0.25 (300 runs) | 129.6 | 128.6 ± 15.0 (95% CI) |

### 3. Where bistability exists

![Bifurcation diagram](bifurcation_diagram.png)

Two stable states exist only for B between about 56,000 and 244,000. The standard
parameters (B = 200,000) sit inside this window, with steady states at 85.5
(stable), 247.6 (unstable) and 566.9 (stable).

### 4. Tau-leaping: faster, but rare-event errors grow with step size and system size

Tau-leaping jumps forward a fixed time step τ and draws Poisson numbers of reactions.
Error in the switching time (thousands of runs per entry):

| Scale | τ = 0.1 | τ = 0.3 | τ = 1.0 |
|---|---|---|---|
| 0.25 | −1% | −4% | −52% |
| 0.5 | +1% | +0.2% | −66% |
| 1.0 | – | +8.5% | −84% |

At small system sizes the exact Gillespie method is fast enough, so tau-leaping
only pays off once each step bundles dozens of reactions; but the step must shrink
as the system grows to keep rare-event times accurate.

### 5. Chemical Langevin equation: small model error for these parameters

For a one-species system the Langevin equation has its own exact switching-time
formula, which separates **model error** (is the equation right?) from
**discretisation error** (is it solved accurately?).

| Scale | Master equation (exact) | Langevin (exact) | Model error |
|---|---|---|---|
| 0.25 | 129.6 | 129.5 | −0.1% |
| 1.0 | 50,308 | 50,153 | −0.3% |
| 4.0 | 1.58 × 10¹⁵ | 1.56 × 10¹⁵ | −1.2% |

The model error grows with system size, but slowly for these parameters.

## Files

| File | What it does |
|---|---|
| `schlogl_preview.py` | Steady states, exact distribution, exact switching times, plot |
| `party.py` | A tiny birth–death simulation, used for learning |
| `gillespie.py` | General Gillespie simulator, with two validation tests |
| `bifurcation.py` | Bifurcation diagram of the rate law against B |
| `tau_leaping.py` | Tau-leaping simulator and accuracy/speed comparison |
| `langevin.py` | Chemical Langevin equation: exact switching times and Euler–Maruyama simulation |

## How to run

```
pip install -r requirements.txt
python schlogl_preview.py
python gillespie.py
python bifurcation.py
python tau_leaping.py     # about 1–3 minutes
python langevin.py
```

All simulations use fixed random seeds, so results are reproducible.

## Next steps

- Fair speed comparison of Gillespie vs tau-leaping at larger system sizes
- Milstein scheme and convergence orders for the Langevin equation
- Linear noise approximation
- Importance sampling for rare switches
- A two-species genetic toggle switch
