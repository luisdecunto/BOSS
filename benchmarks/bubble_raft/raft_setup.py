"""One start for all tools: 50 bubbles of 2 mm at the bottom of a soapy liquid with air above, in 2D. Liquid as in the 'clustering' example of Karnakov et al. (2022)."""
import numpy as np
LX, LY, HL, D, NB, TEND = .030, .032, .020, .002, 50, .6       # box, liquid height, bubble diameter, number, end time [m, s]
RHO, RHOG, MU, MUG, SIG, G = 1000., 30., 2e-3, 2e-5, .018, 10.
def centres(): r = np.random.default_rng(1); return np.array([((i+.5+.25*(j % 2)-.125)*.003, .0019+.0027*j) for j in range(5) for i in range(10)])+r.uniform(-2.5e-4, 2.5e-4, (50, 2))
def liquid(n, s=8):                                             # liquid content of every cell, n cells per bubble diameter; rows from the bottom
    nx, ny = int(round(LX/D*n)), int(round(LY/D*n)); x, y = (np.arange(nx*s)+.5)/(nx*s)*LX, (np.arange(ny*s)+.5)/(ny*s)*LY; f = np.repeat((y < HL)[:, None], nx*s, 1)
    for a, b in centres(): f &= (x[None]-a)**2+(y[:, None]-b)**2 > D*D/4
    return f.reshape(ny, s, nx, s).mean((1, 3))
def count(al):                                                  # gas regions under the open air, and the gas they hold; walls at the sides are periodic
    from scipy.ndimage import label
    g = al < .5; L, k = label(g)
    for a, b in {(a, b) for a, b in zip(L[:, 0], L[:, -1]) if a and b and a != b}: L[L == b] = a
    air = set(L[-1][L[-1] > 0]); keep = [r for r in np.unique(L[L > 0]) if r not in air and (L == r).sum() >= 8]; return len(keep)
