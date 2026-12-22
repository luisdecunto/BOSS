"""Draws the OSSS logo. From left to right: a bubble (O), an S as a mesh, a plain S, and an S made by a crack. The small version has no mesh. python make_logo.py FamiljenGrotesk.ttf   (needs numpy, shapely, fonttools, cairosvg)
The font (Familjen Grotesk, SIL Open Font License) is only needed for the word; the files contain outlines."""
import os, sys, numpy as np, cairosvg
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from shapely.geometry import LineString, Point, Polygon
INK, MAIN, ACCENT, GROUND = "#0C2730", "#0B6E7F", "#FF7A3D", "#EAF3F4"; D = os.path.dirname(os.path.abspath(__file__))
CUTS, CRACK, AMP, PER = (39.5, 54.5, 69.5), 83, 9.5, 92     # places of the three smooth cuts and of the crack; swing and wavelength of the S curves
CORNERS = ((-2, 0), (8, 2), (17, -2.2), (25, 2), (34, -2.4), (42, 2.2), (51, -2.2), (59, 2.2), (68, -2), (76, 1.6), (88, -1.4), (98, 0))      # crack: (height, jump to the side)
def curve(x, y): return x+AMP*np.sin(2*np.pi*(np.asarray(y)-50)/PER)
def pieces(small=False):                                   # left piece with the O, S as a mesh, plain S, S made by the crack (two parts)
    R, gap, wide = (50, 5.4, 1.5) if small else (48, 4.2, 1.); y = np.linspace(-20, 120, 900); d = Point(50, 50).buffer(R, 256)
    for x in CUTS: d = d.difference(LineString(np.c_[curve(x, y), y]).buffer(gap/2, 16))
    left, s1, s2, right = sorted(d.geoms, key=lambda g: g.centroid.x); Y, X = np.mgrid[30:95:.4, 2:50:.4]
    r, x0, y0 = max((left.exterior.distance(Point(u, v)), u, v) for u, v in zip(X.ravel(), Y.ravel()) if left.contains(Point(u, v))); left = left.difference(Point(x0, y0).buffer(r-4.4, 96))
    H = np.array(CORNERS, float); m = curve(CRACK, H[:, 0])+H[:, 1]; t = np.linspace(1.9, 1.1, len(H))*wide; right = right.difference(Polygon(np.r_[np.c_[m-t, H[:, 0]], np.c_[m+t, H[:, 0]][::-1]]).buffer(0))
    if not small: z = [(float(curve(CUTS[0] if k % 2 else CUTS[1], v)), v) for k, v in enumerate(58+np.arange(-12, 13)*8.2)]; s1 = s1.difference(LineString([q for q in z if np.hypot(q[0]-50, q[1]-50) < 48.5]).buffer(.75, join_style=2))
    return left, s1, s2, right
def path(g): return "".join("M"+"L".join(f"{a:.2f} {b:.2f}" for a, b in np.array(c.coords)[:-1])+"Z" for q in [g.simplify(.006)] for c in (q.exterior, *q.interiors))
def mark(main, accent, small=False): return "".join(f'<path fill-rule="evenodd" d="{path(q)}" fill="{accent if i == 2 else main}"/>' for i, g in enumerate(pieces(small)) for q in getattr(g, "geoms", [g]) if q.area > .5)
def word(font, x, base, size, color, track=-.015):
    f = instantiateVariableFont(TTFont(font), {"wght": 600}); G, cm, s, out = f.getGlyphSet(), f.getBestCmap(), size/f["head"].unitsPerEm, ""
    for c in "osss": p = SVGPathPen(G, lambda v: f"{v:.2f}"); G[cm[ord(c)]].draw(TransformPen(p, (s, 0, 0, -s, x, base))); out += f'<path d="{p.getCommands()}" fill="{color}"/>'; x += (G[cm[ord(c)]].width+track*f["head"].unitsPerEm)*s
    return out, x
def save(name, body, w, h=100, px=1024, bg=""):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h}" role="img" aria-label="OSSS">{bg}{body}</svg>'; open(f"{D}/{name}.svg", "w").write(svg); cairosvg.svg2png(bytestring=svg.encode(), write_to=f"{D}/{name}.png", output_width=px)
if __name__ == "__main__":
    save("osss-mark", mark(MAIN, ACCENT), 100); save("osss-mark-dark", mark("#FFFFFF", ACCENT), 100); save("osss-mark-one-colour", mark(INK, INK), 100); save("osss-small", mark(MAIN, ACCENT, True), 100, px=64)
    save("osss-app-icon", f'<g transform="translate(15 15) scale(.70)">{mark("#FFFFFF", ACCENT, True)}</g>', 100, bg=f'<rect width="100" height="100" rx="23" fill="{INK}"/>')
    for n, m, c in (("osss-logo", MAIN, INK), ("osss-logo-dark", "#FFFFFF", "#FFFFFF")): t, x = word(sys.argv[1], 114, 71.5, 82, c); save(n, mark(m, ACCENT)+t, x+4, px=1600)
    cairosvg.svg2pdf(url=f"{D}/osss-logo.svg", write_to=f"{D}/osss-logo.pdf")
