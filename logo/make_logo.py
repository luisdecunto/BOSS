"""Draws the OSSS logo: a disc cut by three S curves. python make_logo.py FamiljenGrotesk.ttf   (needs numpy, shapely, fonttools, cairosvg)
The font (Familjen Grotesk, SIL Open Font License) is only needed for the word; the files contain outlines."""
import os, sys, numpy as np, cairosvg
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from shapely.geometry import LineString, Point
INK, MAIN, ACCENT, GROUND = "#0C2730", "#0B6E7F", "#FF7A3D", "#EAF3F4"; D = os.path.dirname(os.path.abspath(__file__))
def bands(pitch=21, amp=10, per=88, gap=6, R=48, lines=3):
    y = np.linspace(-20, 120, 900); d = Point(50, 50).buffer(R, 256)
    for i in range(lines): d = d.difference(LineString(np.c_[50+(i-(lines-1)/2)*pitch+amp*np.sin(2*np.pi*(y-50)/per), y]).buffer(gap/2, 16))
    return sorted(d.geoms, key=lambda g: g.centroid.x)
def path(g): return "M"+"L".join(f"{a:.2f} {b:.2f}" for a, b in np.array(g.simplify(.006).exterior.coords)[:-1])+"Z"
def mark(main, accent, small=False): return "".join(f'<path d="{path(g)}" fill="{accent if i == 2 else main}"/>' for i, g in enumerate(bands(gap=8, amp=10.5, R=50) if small else bands()))
def word(font, x, base, size, color, track=-.015):
    f = instantiateVariableFont(TTFont(font), {"wght": 600}); G, cm, s, out = f.getGlyphSet(), f.getBestCmap(), size/f["head"].unitsPerEm, ""
    for c in "osss": p = SVGPathPen(G, lambda v: f"{v:.2f}"); G[cm[ord(c)]].draw(TransformPen(p, (s, 0, 0, -s, x, base))); out += f'<path d="{p.getCommands()}" fill="{color}"/>'; x += (G[cm[ord(c)]].width+track*f["head"].unitsPerEm)*s
    return out, x
def save(name, body, w, h=100, px=1024, bg=""):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h}" role="img" aria-label="OSSS">{bg}{body}</svg>'; open(f"{D}/{name}.svg", "w").write(svg); cairosvg.svg2png(bytestring=svg.encode(), write_to=f"{D}/{name}.png", output_width=px)
if __name__ == "__main__":
    save("osss-mark", mark(MAIN, ACCENT), 100); save("osss-mark-dark", mark("#FFFFFF", ACCENT), 100); save("osss-mark-one-colour", mark(INK, INK), 100); save("osss-small", mark(MAIN, ACCENT, True), 100, px=64)
    save("osss-app-icon", f'<g transform="translate(19 19) scale(.62)">{mark("#FFFFFF", ACCENT)}</g>', 100, bg=f'<rect width="100" height="100" rx="23" fill="{INK}"/>')
    for n, m, c in (("osss-logo", MAIN, INK), ("osss-logo-dark", "#FFFFFF", "#FFFFFF")): t, x = word(sys.argv[1], 114, 71.5, 82, c); save(n, mark(m, ACCENT)+t, x+4, px=1600)
    cairosvg.svg2pdf(url=f"{D}/osss-logo.svg", write_to=f"{D}/osss-logo.pdf")
