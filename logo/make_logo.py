"""Draws the BLOSS logo. Every letter shows a kind of physics: a B that dissolves into gas, an L with a crack and the stress around its tip, an O as a mesh, an S with a flow, an S with heat.
The stress and the flow are calculated (stress.py, flow_s.py, both FEniCSx; results in stress.npz and flow_s.npz).
python make_logo.py   (needs numpy, matplotlib, shapely and cairosvg; no font is used)"""
import os
import cairosvg, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
D = os.path.dirname(os.path.abspath(__file__)); INK, MAIN, ACCENT = "#0C2730", "#0B6E7F", "#FF7A3D"; HEAT = ("#FFC896", "#FFA566", "#FF7A3D", "#E9571F", "#C93F12"); GREY = ("#B9C2C6", "#8E9BA1", "#64757C", "#38505A", INK)      # same steps for heat in black and white
H, W, GAP, GAP_O = 100., 23., 7.5, 6.                       # height, stroke width, clear distance between the S and from the O to the first S
DISC = Point(H/2, H/2).buffer(H/2, 256)


def ring(nr=3, na=28, g=1.4):                               # the O; nr rings of na cells, g = width of the mesh lines
    c, r = Point(H/2, H/2), H/2-W; o = DISC.difference(c.buffer(r, 256)); a = 2*np.pi*(np.arange(na)+.5)/na if na else []
    lines = [c.buffer(r+W*k/nr, 256).exterior.buffer(g/2) for k in range(1, nr)]+[LineString([(H/2+q*np.cos(t), H/2+q*np.sin(t)) for q in (r-1, H/2+1)]).buffer(g/2) for t in a]; return o.difference(unary_union(lines)) if lines else o


def letter(t0=27, t1=30.5, top=.47, n=1200):               # an S of circle arcs: t0, t1 = length of the ends; top = share of the height in the upper bowl (a bit under half, or it looks top-heavy)
    a, b = (H-W)*top/2, (H-W)*(1-top)/2; s, t = [0.], [np.pi]  # heading along the stroke, starting at the upper end and going left
    for l, k in ((t0, 0), (np.pi*a, 1/a), (np.pi*b, -1/b), (t1, 0)): m = max(3, int(l*6)); s += list(s[-1]+l*np.arange(1, m+1)/m); t += list(t[-1]+k*l*np.arange(1, m+1)/m)
    h = np.interp(np.linspace(0, s[-1], n), s, t); p = np.c_[np.cumsum(np.cos(h)), np.cumsum(-np.sin(h))]; p[:, 1] -= p[:, 1].min(); p = p*(H-W)/np.ptp(p[:, 1])+[0, W/2]; return LineString(p).buffer(W/2, 64, cap_style=2, join_style=1), p
def bee(top=.47, l0=19., l1=21.5):                        # the B: a stem and two bowls with the same stroke and proportions as the S
    x0, a, b = W/2, (H-W)*top/2, (H-W)*(1-top)/2; t = np.linspace(-np.pi/2, np.pi/2, 200); bowl = lambda y, r, l: LineString(np.r_[[[x0, y-r]], np.c_[x0+l+r*np.cos(t), y+r*np.sin(t)], [[x0, y+r]]]).buffer(W/2, 64, cap_style=2, join_style=2)
    return unary_union([bowl(W/2+a, a, l0), bowl(H-W/2-b, b, l1), LineString([(x0, 0), (x0, H)]).buffer(W/2, cap_style=2)])


def heat(g, p, colours):                                    # colour steps across the stroke, as in a contour plot
    n, m = len(colours), len(p); return [(LineString(p[int(i/n*m):min(m, int((i+1)/n*m)+(14 if i < n-1 else 1))]).buffer(W/2, 64, cap_style=2, join_style=1).intersection(g.buffer(.01)), c) for i, c in enumerate(colours)]
def gas(g, k=36., ax=.55, ay=.84, d=4.9, r0=.85):           # dots that grow away from the top left corner until they join into a solid
    dots, line = [], lambda x: (x, (k-x*ax)/ay)
    for j, y in enumerate(np.arange(2.1, H, d*.866)):
        for x in np.arange(d*.6+(j % 2)*d/2, H, d):
            q = Point(x, y); u = (x*ax+y*ay)/k; r = r0+(d*.6-r0)*min(1, u)**1.25
            if u < 1.06 and q.buffer(r*.97).within(g): dots.append(q.buffer(r, 32).intersection(g))
    hole = min(g.interiors, key=lambda q: q.centroid.y); rim = Polygon(hole).buffer(2.6, join_style=2).difference(Polygon(hole)).intersection(Polygon([(-50, (.72*k+50*ax)/ay), (150, (.72*k-150*ax)/ay), (150, 200), (-50, 200)]))      # a clean edge around the upper hole
    m = unary_union(dots+[rim, g.intersection(Polygon([line(-300), line(400), (400, 3000), (-300, 3000)]))]).buffer(.12).buffer(-.12).buffer(-.5).buffer(.5, 32)      # the last step removes thin splinters
    return unary_union([q for q in m.geoms if q.area > 1.5])


def path(g): return "".join("M"+"L".join(f"{a:.2f} {b:.2f}" for a, b in np.array(c.coords)[:-1])+"Z" for q in getattr(g.simplify(.01), "geoms", [g.simplify(.01)]) if q.area > .1 for c in (q.exterior, *q.interiors))
def draw(parts): return "".join(f'<path fill-rule="evenodd" d="{path(g)}" fill="{c}"/>' for g, c in parts)


FOOT = 54.                                                  # length of the foot of the L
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
def logo(S1="flow", S2="heat", main=MAIN, r0=.85, hot=HEAT, tint=TEAL, last=None):
    g = ell(); (l, o, a, c), w = word(g); S, p = letter(); at = lambda g, x: affinity.translate(g, x, 0); el = stress(g, tint) if tint else [(stress(g, TEAL)[0][0], 0)]
    ess = lambda k, col: heat(S, p, hot) if k == "heat" else [({"flow": lambda: flow(S), "plain": lambda: S}[k](), col)]
    return draw([(gas(bee(), r0=r0), main)]+[(at(q, l), k or main) for q, k in el]+[(at(ring(), o), main)]+[(at(q, a), k) for q, k in ess(S1, main)]+[(at(q, c), k) for q, k in ess(S2, last or main)]), w
def small(main=MAIN, accent=ACCENT): (l, o, a, c), w = word(ell()); S = letter()[0]; at = lambda g, x: affinity.translate(g, x, 0); return draw([(bee(), main), (at(ell(), l), main), (at(ring(2, 16, 2.6), o), main), (at(S, a), main), (at(S, c), accent)]), w
def save(name, q, px, bg="", pad=2, h=100):
    b, w = q; s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad} {w+2*pad:.1f} {h+2*pad}" role="img" aria-label="BLOSS">{bg}{b}</svg>'; open(f"{D}/{name}.svg", "w").write(s); cairosvg.svg2png(bytestring=s.encode(), write_to=f"{D}/{name}.png", output_width=px)
LIGHT = ("#E9571F", ACCENT, "#FFC896", "#A9CDD3", "#D6E7EA", "#FFFFFF"); GREYS = ("#FFFFFF", "#C9D0D3", "#8E9BA1", "#64757C", "#38505A", INK)
if __name__ == "__main__":
    save("bloss-logo", logo(), 1600); save("bloss-logo-dark", logo(main="#FFFFFF", r0=1.05, tint=LIGHT), 1600)
    save("bloss-logo-black-white", logo(main=INK, r0=1., hot=GREY, tint=GREYS), 1600); save("bloss-logo-one-ink", logo("flow", "plain", INK, 1., None, None), 1600)      # one ink: for stamps and engraving, no greys
    save("bloss-logo-small", small(), 320); save("bloss-logo-small-dark", small("#FFFFFF"), 320); B = bee(); mid = lambda g: affinity.translate(g, (100-B.bounds[2])/2, 0)
    save("bloss-icon", (draw([(mid(gas(B)), MAIN)]), 100), 512); save("bloss-icon-small", (draw([(mid(B), MAIN)]), 100), 64); save("bloss-app-icon", (f'<g transform="translate(20 20) scale(.6)">{draw([(mid(gas(B, 33., d=6.2, r0=1.2)), "#FFFFFF")])}</g>', 100), 512, f'<rect width="100" height="100" rx="23" fill="{MAIN}"/>', 0)
    cairosvg.svg2pdf(url=f"{D}/bloss-logo.svg", write_to=f"{D}/bloss-logo.pdf")
