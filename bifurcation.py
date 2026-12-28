"""
Bifurcation diagram for the Schlogl model (rate law, scale 1).

The rate law:   dx/dt = f(x) = c1*A*x^2/2 - c2*x^3/6 + c3*B - c4*x

Steady states are where f(x) = 0 (nothing changes).
  - STABLE   (a valley): f'(x) < 0. Push x up a bit -> f < 0 -> x comes back down.
  - UNSTABLE (a hilltop): f'(x) > 0. Push x up a bit -> f > 0 -> x runs away.

We turn one "knob", B (the amount of raw material B), and for each setting
find all steady states and whether each is stable. Plotting them against B
gives the bifurcation diagram.
"""
import numpy as np
import matplotlib.pyplot as plt

c1, c2, c3, c4 = 3e-7, 1e-4, 1e-3, 3.5
A = 1e5
B_standard = 2e5


def steady_states(B):
    """Real roots of the cubic f(x) = 0, with True/False for stability."""
    coeffs = [-c2 / 6, c1 * A / 2, -c4, c3 * B]      # x^3, x^2, x, constant
    roots = np.roots(coeffs)
    real = np.sort(roots[np.abs(roots.imag) < 1e-6].real)
    real = real[real > 0]                             # counts can't be negative
    slope = -c2 / 2 * real**2 + c1 * A * real - c4    # f'(x)
    return real, slope < 0


# Sweep the knob and sort the steady states into three branches
B_values = np.linspace(0.3e5, 3.5e5, 3000)
B_lo = B_hi = None
low, middle, high = ([], []), ([], []), ([], [])   # (B list, x list) per branch
for B in B_values:
    xs, is_stable = steady_states(B)
    if len(xs) == 3:                       # inside the window: all three
        for branch, x in zip((low, middle, high), xs):
            branch[0].append(B); branch[1].append(x)
        B_lo = B if B_lo is None else B_lo
        B_hi = B
    elif B_lo is None:                     # left of window: only the low state
        low[0].append(B); low[1].append(xs[0])
    else:                                  # right of window: only the high state
        high[0].append(B); high[1].append(xs[0])

print(f"Bistable window: B from {B_lo:,.0f} to {B_hi:,.0f}")
xs, st = steady_states(B_standard)
print(f"At the standard B = {B_standard:,.0f}: steady states {np.round(xs, 1)}, "
      f"stable = {[bool(v) for v in st]}")

# Plot
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.axvspan(B_lo, B_hi, color="#f0efec", zorder=0, label="Bistable window")
ax.plot(*low, color="#2a78d6", lw=2, label="Stable (valley)")
ax.plot(*high, color="#2a78d6", lw=2)
ax.plot(*middle, color="#eb6834", lw=2, ls="--", label="Unstable (hilltop)")
ax.axvline(B_standard, color="#52514e", lw=1, ls=":")
ax.text(B_standard + 4000, 20, "standard\nparameters", fontsize=9, color="#52514e")
ax.set_xlabel("B (amount of raw material B, molecules)")
ax.set_ylabel("Steady-state number of X molecules")
ax.set_title("Schlögl model: two stable states inside the window")
ax.grid(True, color="#e5e4e0", lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("bifurcation_diagram.png", dpi=150)
print("Saved plot: bifurcation_diagram.png")
