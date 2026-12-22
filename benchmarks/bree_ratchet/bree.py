"""Tube wall under steady pull (pressure) while a temperature difference across it goes on and off (Bree 1967). Ideal plastic steel.
X = pull / yield stress, Y = elastic thermal stress at the surface / yield stress. Growth of the wall per cycle, exact, in units of (yield stress / stiffness)."""
import numpy as np
E, SY = 2e5, 200.                                            # MPa; stiffness and yield stress. Poisson's ratio has no influence, 0.3 is used
CASES = {"settles": (.4, 1.5), "cycles": (.2, 3.), "grows": (.8, 2.), "grows_fast": (.5, 3.)}; NC = 8          # one point per region of Bree's diagram, number of heating cycles
def growth(X, Y):
    if Y*(1-X) <= 1: return max(0., 2*Y*(1-2*np.sqrt((1-X)/Y)))          # one surface yields when hot, the other when cold
    return max(0., 2*Y*(X-1/Y))                                          # both surfaces also yield in compression
def thermal(Y, x): return 2*Y*SY/E*x                                      # thermal strain across the wall, x from -1/2 to 1/2
def layers(X, Y, n=4000, cycles=60):                                      # independent check: a stack of n bars that share one length
    x = (np.arange(n)+.5)/n-.5; ep = np.zeros(n); out = []
    def solve(th):                                                        # length for which the mean stress is right
        lo, hi = -.1, 2.
        for _ in range(70): m = (lo+hi)/2; s = np.clip(E*(m-ep-th), -SY, SY).mean(); lo, hi = (m, hi) if s < X*SY else (lo, m)
        return (lo+hi)/2
    for c in range(cycles):
        for th in (thermal(Y, x), 0*x): e = solve(th); s = np.clip(E*(e-ep-th), -SY, SY); ep = e-th-s/E
        out.append(e)
    return np.array(out)*E/SY
if __name__ == "__main__":
    for k, (X, Y) in CASES.items(): r = layers(X, Y); print(k, X, Y, "exact", round(growth(X, Y), 5), "layers", round(r[-1]-r[-2], 5), "first cycles", np.round(np.diff(r[:6]), 3))
