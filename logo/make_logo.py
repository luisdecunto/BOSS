"""Draws the OSSS logo: an O that holds three S; the first S is a mesh, the last one holds rising bubbles. The small version has neither. python make_logo.py FamiljenGrotesk.ttf   (needs numpy, shapely, fonttools, cairosvg)
The font (Familjen Grotesk, SIL Open Font License) is only needed for the word; the files contain outlines."""
import os, sys, numpy as np, cairosvg
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from shapely.geometry import LineString, Point
INK, MAIN, ACCENT, GROUND = "#0C2730", "#0B6E7F", "#FF7A3D", "#EAF3F4"; D = os.path.dirname(os.path.abspath(__file__))
PITCH, AMP, PER = 17.5, 9.5, 88                            # distance, swing and wavelength of the S curves
def curve(i, y): return 50+(i-1.5)*PITCH+AMP*np.sin(2*np.pi*(y-50)/PER)
def bands(gap=4.2, R=48):                                  # O cut by four curves: side, S, S, S, side
    y = np.linspace(-20, 120, 900); d = Point(50, 50).buffer(R, 256)
    for i in range(4): d = d.difference(LineString(np.c_[curve(i, y), y]).buffer(gap/2, 16))
    return sorted(d.geoms, key=lambda g: g.centroid.x)
def mesh(band, i, step=16.4, off=8.0, g=1.5):              # cut band i into triangles with one zigzag line
    y = 50+off+np.arange(-12, 13)*step/2; v = [(curve(i-1 if k % 2 else i, t), t) for k, t in enumerate(y)]; z = LineString([q for q in v if np.hypot(q[0]-50, q[1]-50) < 48.5]); return [q for q in band.difference(z.buffer(g/2, join_style=2)).geoms if q.area > 1]
RISING = ((90, -.3, 1.2), (83.5, .4, 1.7), (76.5, -.6, 1.5), (70, .5, 2.2), (62, -.5, 2.0), (54.5, .6, 2.5), (45.5, -.5, 2.7), (36, .5, 3.1), (25.5, -.4, 3.5), (14, .4, 3.7))
def bubbles(band, i):                                      # holes in band i: (height, place across the band from -1 to 1, radius)
    for y, a, r in RISING: band = band.difference(Point((curve(i-1, y)+curve(i, y))/2+a*(5.5-r), y).buffer(r, 48))
    return [band]
def path(g): return "".join("M"+"L".join(f"{a:.2f} {b:.2f}" for a, b in np.array(c.coords)[:-1])+"Z" for q in [g.simplify(.006)] for c in (q.exterior, *q.interiors))
def mark(main, accent, small=False):
    b = bands(5.2, 50) if small else bands(); return "".join(f'<path fill-rule="evenodd" d="{path(q)}" fill="{accent if i == 2 else main}"/>' for i, g in enumerate(b) for q in (mesh(g, 1) if i == 1 and not small else bubbles(g, 3) if i == 3 and not small else [g]))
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
