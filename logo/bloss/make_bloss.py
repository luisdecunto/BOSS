"""Draws the BLOSS logo from the letters of ../make_logo.py and a new L.
python make_bloss.py      (needs numpy, shapely, matplotlib and cairosvg; stress.npz and flow_s.npz come from stress.py and flow_s.py)"""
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
def stress(g, colours, levels=(1.17, 1.28, 1.43, 1.7, 2.2)):       # the crack in white, and steps of colour from the calculated stress, highest at the tip of the crack
    d = np.load(D+"/stress.npz"); X = d["x"]; ax = plt.figure().gca(); q = d["crack"].copy(); q[:, 1] = H-q[:, 1]; g = g.difference(Polygon(q).buffer(0)); out, tip = [(g, colours[-1])], Point(q[len(q)//2-1])
    for l, k in zip(levels, colours[-2::-1]):
        a = Polygon()
        for q in ax.tricontourf(X[:, 0], H-X[:, 1], d["tri"], d["stress"], [l, 1e9]).get_paths()[0].to_polygons():
            if len(q) > 5: a = a.symmetric_difference(Polygon(q).buffer(0))
        out.append((unary_union([b for b in getattr(a, 'geoms', [a]) if b.distance(tip) < 1]).intersection(g).simplify(.05), k))          # only the zone at the tip, not the small spots at the bends
    return out
def flow(g, levels=(.156, .5, .844), whirl=(1.012, -.015), w=2.1):      # white lines: calculated streamlines, three in the main stream and one in each of the two whirls
    d = np.load(D+"/flow_s.npz"); X = d["x"]*100; c = plt.figure().gca().tricontour(X[:, 0], X[:, 1], d["tri"], d["psi"], sorted((*levels, *whirl))); cut = []
    for l, segs in zip(c.levels, c.allsegs):
        for s in segs:
            if len(s) < 8: continue
            s = smooth(np.array(s, float)); s[:, 1] = H-s[:, 1]
            if 0 < l < 1: s = np.r_[[s[0]+(s[0]-s[3])*3], s, [s[-1]+(s[-1]-s[-4])*3]]
            cut.append(LineString(s).buffer((w if 0 < l < 1 else .75*w)/2))
    return g.difference(unary_union(cut))
def word(L):
    S, B, prev, out = letter()[0], bee(), bee(), []
    for g, gap in ((L, GAP), (DISC, GAP_O-1), (S, GAP_O), (S, GAP)):
        lo, hi = 0., 900.
        for _ in range(50): m = (lo+hi)/2; q = affinity.translate(g, m, 0); lo, hi = (lo, m) if q.distance(prev) >= gap and q.bounds[2] > prev.bounds[2] else (m, hi)
        prev = affinity.translate(g, hi, 0); out.append(hi)
    return out, prev.bounds[2]
TEAL = ("#E9571F", ACCENT, "#FFC896", "#7FB6BF", "#3C8E9B", MAIN)
def logo(S1="crack", S2="flow", main=MAIN, r0=.85, hot=HEAT, tint=TEAL, last=None):
    g = ell(); (l, o, a, c), w = word(g); S, p = letter(); at = lambda g, x: affinity.translate(g, x, 0); el = stress(g, tint) if tint else [(stress(g, TEAL)[0][0], 0)]
    ess = lambda k, col: heat(S, p, hot) if k == "heat" else [({"crack": lambda: crack(S, p), "flow": lambda: flow(S), "plain": lambda: S}[k](), col)]
    return draw([(gas(bee(), r0=r0), main)]+[(at(q, l), k or main) for q, k in el]+[(at(ring(), o), main)]+[(at(q, a), k) for q, k in ess(S1, main)]+[(at(q, c), k) for q, k in ess(S2, last or main)]), w
def small(main=MAIN, accent=ACCENT): (l, o, a, c), w = word(ell()); S = letter()[0]; at = lambda g, x: affinity.translate(g, x, 0); return draw([(bee(), main), (at(ell(), l), main), (at(ring(2, 16, 2.6), o), main), (at(S, a), main), (at(S, c), accent)]), w
def save(name, q, px):
    b, w = q; s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 {w+4:.1f} 104" role="img" aria-label="BLOSS">{b}</svg>'; open(f"{D}/{name}.svg", "w").write(s); cairosvg.svg2png(bytestring=s.encode(), write_to=f"{D}/{name}.png", output_width=px)
LIGHT = ("#E9571F", ACCENT, "#FFC896", "#A9CDD3", "#D6E7EA", "#FFFFFF"); GREYS = ("#FFFFFF", "#C9D0D3", "#8E9BA1", "#64757C", "#38505A", INK)
if __name__ == "__main__":
    A = logo("flow", "heat"); B = logo("flow", "heat", main="#FFFFFF", r0=1.05, tint=LIGHT); C = logo("flow", "heat", INK, 1., GREY, GREYS); E = logo("flow", "plain", INK, 1., None, None); F, G = small(), small("#FFFFFF"); w = A[1]
    for n, q, x in (("bloss-logo", A, 1600), ("bloss-logo-dark", B, 1600), ("bloss-logo-black-white", C, 1600), ("bloss-logo-one-ink", E, 1600), ("bloss-logo-small", F, 320), ("bloss-logo-small-dark", G, 320)): save(n, q, x)
    T = lambda x, y, s, q: f'<g transform="translate({x} {y}) scale({s})">{q[0]}</g>'; b = f'<rect x="-12" y="112" width="{w+24}" height="124" fill="{INK}"/>'+T(0, 0, 1, A)+T(0, 124, 1, B)+T(0, 252, .48, C)+T(w*.52, 252, .48, E)+T(0, 318, .3, F)+T(w*.4, 326, .15, F)+T(w*.65, 326, .15, A)
    cairosvg.svg2png(bytestring=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-12 -12 {w+24:.0f} 372"><rect x="-12" y="-12" width="900" height="900" fill="#fff"/>{b}</svg>'.encode(), write_to=D+"/bloss-overview.png", output_width=1300)
