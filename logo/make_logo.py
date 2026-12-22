"""Draws the OSSS logo: an O as a mesh and three S that carry a crack, gas and heat. The first S runs parallel to the O, the last one is made of circle arcs, the middle one is in between.
python make_logo.py   (needs numpy, shapely and cairosvg; no font is used)"""
import os
import cairosvg, numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
D = os.path.dirname(os.path.abspath(__file__)); INK, MAIN, ACCENT = "#0C2730", "#0B6E7F", "#FF7A3D"; HEAT = ("#FFC896", "#FFA566", "#FF7A3D", "#E9571F", "#C93F12")
H, W, GAP = 100., 23., 8.                                   # height, stroke width, clear distance between letters
DISC = Point(H/2, H/2).buffer(H/2, 256)


def ring(nr=3, na=28, g=1.4):                               # the O; nr rings of na cells, g = width of the mesh lines
    c, r = Point(H/2, H/2), H/2-W; o = DISC.difference(c.buffer(r, 256)); a = 2*np.pi*(np.arange(na)+.5)/na if na else []
    lines = [c.buffer(r+W*k/nr, 256).exterior.buffer(g/2) for k in range(1, nr)]+[LineString([(H/2+q*np.cos(t), H/2+q*np.sin(t)) for q in (r-1, H/2+1)]).buffer(g/2) for t in a]; return o.difference(unary_union(lines)) if lines else o


# centre lines: a list of (length, curvature) gives the heading along the stroke, starting at the upper end and going left
def heading(parts):
    s, t = [0.], [np.pi]
    for l, k in parts: m = max(3, int(l*6)); s += list(s[-1]+l*np.arange(1, m+1)/m); t += list(t[-1]+k*l*np.arange(1, m+1)/m)
    return np.array(s), np.array(t)
def parallel(r1=17, r2=20, t1=14, t2=18): R, h = H/2+GAP+W/2, H/2-W/2; a, b = np.arcsin((h-r1)/(R+r1)), np.arcsin((h-r2)/(R-r2)); return heading([(t1, 0), (r1*(np.pi/2+a), 1/r1), (R*(a+b), -1/R), (r2*(np.pi/2-b), -1/r2), (t2, 0)])
def arcs(t=16): r = (H-W)/4; return heading([(t, 0), (np.pi*r, 1/r), (np.pi*r, -1/r), (t, 0)])
def mix(A, B, k, n=1200): u = np.linspace(0, 1, n); q = lambda C: np.interp(u*C[0][-1], *C); t = q(A)*(1-k)+q(B)*k; p = np.c_[np.cumsum(np.cos(t)), np.cumsum(-np.sin(t))]; p[:, 1] -= p[:, 1].min(); p *= (H-W)/np.ptp(p[:, 1]); return p+[0, W/2]
def letters():
    A, B, out, prev = parallel(), arcs(), [], DISC
    for i, k in enumerate((0, .65, 1)):
        p = mix(A, B, k); g = LineString(p).buffer(W/2, 64, cap_style=2, join_style=1)
        if i == 0:                                          # follows the O at the clear distance; the thin tip is rounded
            dx = H/2+H/2+GAP+W/2-p[np.argmin(abs(p[:, 1]-H/2)), 0]; g = affinity.translate(g, dx, 0).difference(DISC.buffer(GAP, 256)); g = max(getattr(g, "geoms", [g]), key=lambda q: q.area); g = g.buffer(-2).buffer(2, 32).union(g.intersection(Polygon([(95, -5), (400, -5), (400, 105), (95, 105)])))
        else:
            lo, hi = -150., 600.
            for _ in range(50): m = (lo+hi)/2; q = affinity.translate(g, m, 0); lo, hi = (lo, m) if q.distance(prev) >= GAP and q.centroid.x > prev.centroid.x else (m, hi)
            dx = hi; g = affinity.translate(g, hi, 0)
        out.append((g, p+[dx, 0])); prev = g
    return out


def frame(p):                                               # position and sideways direction at a fraction u of the stroke
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; d = np.gradient(p, axis=0); d /= np.hypot(*d.T)[:, None]; at = lambda f, u: np.array([np.interp(u*s[-1], s, f[:, 0]), np.interp(u*s[-1], s, f[:, 1])]); return lambda u: (at(p, u), np.array([-at(d, u)[1], at(d, u)[0]]))
CRACKS = ((((-.05, 0), (.06, 1.7), (.14, -2.8), (.21, 2.5), (.29, -2.3), (.37, 2.7), (.45, -2.1), (.53, 2.2), (.61, -1.8), (.69, 1.2), (.76, -.4)), 4., .9), (((.21, 2.5), (.27, 6.2), (.32, 6.4), (.37, 8.6)), 2.1, .8), (((.37, 2.7), (.43, 6), (.48, 5.7), (.55, 8.2)), 2.1, .8), (((.45, -2.1), (.51, -5.8), (.57, -5.3), (.63, -8)), 2.1, .8))
def crack(g, p):                                            # corners as (fraction of the stroke, sideways), width at the start and at the tip
    at, cut = frame(p), []
    for K, w0, w1 in CRACKS:
        q = np.array([at(max(u, 0))[0]+a*at(max(u, 0))[1]+[100*max(-u, 0), 0] for u, a in K]); d = np.gradient(q, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; t = np.linspace(w0/2, w1/2, len(K))[:, None]; cut.append(Polygon(np.r_[q+n*t, (q-n*t)[::-1]]).buffer(0))
    return g.difference(unary_union(cut))
def heat(g, p, colours):                                    # colour steps across the stroke, as in a contour plot
    n, m = len(colours), len(p); return [(LineString(p[int(i/n*m):min(m, int((i+1)/n*m)+(14 if i < n-1 else 1))]).buffer(W/2, 64, cap_style=2, join_style=1).intersection(g.buffer(.01)), c) for i, c in enumerate(colours)]
def gas(g, p, u0=.46, d=4.9, r0=.85):                       # particles that grow along the stroke until they join into a solid
    L = LineString(p); x0, y0, x1, y1 = g.bounds; dots = []
    for j, y in enumerate(np.arange(y0+2.1, y1, d*.866)):
        for x in np.arange(x0-d+(j % 2)*d/2+1.6, x1+d, d):
            q = Point(x, y); u = L.project(q)/L.length; r = r0+(d*.6-r0)*min(1, u/u0)**1.25
            if u < u0+.05 and (q.buffer(r*.9).within(g) if r < d*.47 else q.within(g.buffer(r))): dots.append(q.buffer(r, 32).intersection(g))
    return unary_union(dots+[LineString(p[int(u0*len(p)):]).buffer(W/2+.01, 64, cap_style=2).intersection(g)]).buffer(.12).buffer(-.12)


def path(g): return "".join("M"+"L".join(f"{a:.2f} {b:.2f}" for a, b in np.array(c.coords)[:-1])+"Z" for q in getattr(g.simplify(.01), "geoms", [g.simplify(.01)]) if q.area > .1 for c in (q.exterior, *q.interiors))
def draw(parts): return "".join(f'<path fill-rule="evenodd" d="{path(g)}" fill="{c}"/>' for g, c in parts)
def save(name, body, w, px, bg="", pad=2, h=100):
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad} {w+2*pad:.1f} {h+2*pad}" role="img" aria-label="OSSS">{bg}{body}</svg>'; open(f"{D}/{name}.svg", "w").write(s); cairosvg.svg2png(bytestring=s.encode(), write_to=f"{D}/{name}.png", output_width=px)
if __name__ == "__main__":
    (a, pa), (b, pb), (c, pc) = letters(); w = c.bounds[2]
    full = lambda main, r0=.85: draw([(ring(), main), (crack(a, pa), main), (gas(b, pb, .42, r0=r0), main)]+heat(c, pc, HEAT))
    small = lambda main, accent: draw([(ring(2, 16, 2.6), main), (a, main), (b, main), (c, accent)])
    save("osss-logo", full(MAIN), w, 1600); save("osss-logo-dark", full("#FFFFFF", 1.05), w, 1600); save("osss-logo-one-colour", draw([(ring(), INK), (crack(a, pa), INK), (gas(b, pb, .42, r0=1.), INK), (c, INK)]), w, 1600)
    save("osss-logo-small", small(MAIN, ACCENT), w, 320); save("osss-logo-small-dark", small("#FFFFFF", ACCENT), w, 320)
    save("osss-icon", draw([(ring(), MAIN)]), 100, 512); save("osss-icon-small", draw([(ring(1, 12, 5), MAIN)]), 100, 64); save("osss-app-icon", f'<g transform="translate(17 17) scale(.66)">{draw([(ring(3, 24, 1.9), "#FFFFFF")])}</g>', 100, 512, f'<rect width="100" height="100" rx="23" fill="{MAIN}"/>', 0)
    cairosvg.svg2pdf(url=f"{D}/osss-logo.svg", write_to=f"{D}/osss-logo.pdf")
