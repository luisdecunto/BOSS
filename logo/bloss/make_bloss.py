"""Draws the BLOSS logo from the letters of ../make_logo.py and a new L.
python make_bloss.py      (needs numpy, shapely, matplotlib and cairosvg; flow.npz comes from flow.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))+"/..")
import cairosvg, matplotlib; matplotlib.use("Agg")
import numpy as np, matplotlib.pyplot as plt
from make_logo import *
D = os.path.dirname(os.path.abspath(__file__)); FOOT = 54.
def ell(f=FOOT): return Polygon([(0, 0), (W, 0), (W, H-W), (f, H-W), (f, H), (0, H)])
def smooth(q, n=5):
    for _ in range(n): q[1:-1] = (q[:-2]+2*q[1:-1]+q[2:])/4
    return q
def flow(g, levels=(.156, .5, .844), whirl=(1.008,), corner=(-.0015,), w=2.1):    # white lines: real streamlines, three in the main stream and one in each of the two whirls
    d = np.load(D+"/flow.npz"); X = d["x"]*100; c = plt.figure().gca().tricontour(X[:, 0], X[:, 1], d["tri"], d["psi"], sorted((*corner, *levels, *whirl))); cut = []
    for l, segs in zip(c.levels, c.allsegs):
        for s in segs:
            if len(s) < 8: continue
            s = smooth(np.array(s, float)); s[:, 1] = H-s[:, 1]
            if 0 < l < 1: s = np.r_[[s[0]+(s[0]-s[3])*3], s, [s[-1]+(s[-1]-s[-4])*3]]
            cut.append((LineString(s) if 0 < l < 1 else Polygon(s).exterior).buffer((w if 0 < l < 1 else .75*w)/2))
    return [(g.difference(unary_union(cut)), 0)]
def stress(g, colours):                                    # steps of colour around the inner corner, where the stress in a loaded bracket is highest
    c = Point(W, H-W); R = (15, 27, 41, 58, 200); out, last = [], None
    for r, k in zip(R, colours): q = c.buffer(r, 128); out.append((g.intersection(q if last is None else q.difference(last)), k)); last = q
    return out
def word(L):
    S, B, prev, out = letter()[0], bee(), bee(), []
    for g, gap in ((L, GAP), (DISC, GAP_O-1), (S, GAP_O), (S, GAP)):
        lo, hi = 0., 900.
        for _ in range(50): m = (lo+hi)/2; q = affinity.translate(g, m, 0); lo, hi = (lo, m) if q.distance(prev) >= gap and q.bounds[2] > prev.bounds[2] else (m, hi)
        prev = affinity.translate(g, hi, 0); out.append(hi)
    return out, prev.bounds[2]
TEAL = (ACCENT, "#FFC896", "#7FB6BF", "#3C8E9B", MAIN)
def logo(kind, main=MAIN, r0=.85, hot=HEAT, foot=FOOT):
    L = ell(foot); (l, o, a, c), w = word(L); S, p = letter(); at = lambda g, x: affinity.translate(g, x, 0); el = {"flow": lambda: flow(L), "stress": lambda: stress(L, TEAL), "plain": lambda: [(L, 0)]}[kind]()
    return draw([(gas(bee(), r0=r0), main)]+[(at(g, l), k or main) for g, k in el]+[(at(ring(), o), main), (crack(at(S, a), p+[a, 0]), main)]+(heat(at(S, c), p+[c, 0], hot) if hot else [(at(S, c), main)])), w
def small(main=MAIN, accent=ACCENT): (l, o, a, c), w = word(ell()); S = letter()[0]; at = lambda g, x: affinity.translate(g, x, 0); return draw([(bee(), main), (at(ell(), l), main), (at(ring(2, 16, 2.6), o), main), (at(S, a), main), (at(S, c), accent)]), w
def save(name, q, px):
    b, w = q; s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 {w+4:.1f} 104" role="img" aria-label="BLOSS">{b}</svg>'; open(f"{D}/{name}.svg", "w").write(s); cairosvg.svg2png(bytestring=s.encode(), write_to=f"{D}/{name}.png", output_width=px)
if __name__ == "__main__":
    for k in ("flow", "stress"): save(f"bloss-{k}", logo(k), 1600); save(f"bloss-{k}-dark", logo(k, "#FFFFFF", 1.05), 1600)
    save("bloss-black-white", logo("flow", INK, 1., GREY), 1600); save("bloss-one-ink", logo("flow", INK, 1., None), 1600); save("bloss-small", small(), 320); save("bloss-small-dark", small("#FFFFFF"), 320)
