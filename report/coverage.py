"""Which physics the benchmarks cover: a Venn diagram of the four main fields and a grid of benchmarks against topics. Drawn from `fields` and `topics` in the case files; a single check can have its own `topics`. python report/coverage.py"""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Ellipse
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); import bloss
INK, MUTED, GAP = "#0C2730", "#4A5F66", "#C93F12"; F = [("solids", "Solids", "#0B6E7F"), ("flow", "Flow", "#3C9A9B"), ("heat", "Heat", "#FF7A3D"), ("electromagnetics", "Electromagnetics", "#7B5EA7")]
# topics per field; a topic without a benchmark is a gap
TOPICS = {"Flow": ["laminar flow", "3D flow", "turbulence", "shocks", "free surface", "bubbles", "surface tension", "foam", "porous media", "shear-thinning", "viscoelastic", "yield stress"], "Solids": ["elasticity", "shells", "buckling", "vibration", "large deformation", "rubber", "soft matter", "porous solid", "plasticity", "cyclic loading", "impact", "fracture", "crack driven by liquid", "fatigue", "creep", "contact", "friction", "rigid bodies"], "Heat": ["conduction", "convection", "melting", "radiation", "thermal stress"], "Electro-\nmagnetics": ["electromagnetic waves", "eddy currents", "magnetic forces", "electric forces", "piezo", "magnetic steel"], "Other": ["diffusion, drying", "chemistry", "sound", "grains"]}
IDEA = {"solids+electromagnetics": "magnetic\nforces, piezo", "flow+electromagnetics": "liquid\nmetals", "heat+electromagnetics": "induction,\nmicrowaves", "solids+flow+heat": "hot\nFSI", "flow+heat+electromagnetics": "electric\nmelting"}
POS = {"0001": (.85, .42), "0010": (.68, .72), "0011": (.77, .59), "0100": (.32, .72), "0101": (.71, .30), "0110": (.50, .66), "0111": (.65, .50), "1000": (.14, .42), "1001": (.50, .17), "1010": (.29, .30), "1011": (.39, .24), "1100": (.23, .59), "1101": (.61, .24), "1110": (.35, .50), "1111": (.50, .38)}
C = [bloss.load(c) for c in bloss.cases()]; known = {t for v in TOPICS.values() for t in v}; names = [f[0] for f in F]
for c in C: assert c.get("fields") and set(c["fields"]) <= set(names), (c["id"], "fields"); assert c.get("topics") and set(c["topics"]) <= known, (c["id"], set(c.get("topics", []))-known)


def venn(ax):
    for (x, y, a), (_, n, col) in zip(((.35, .40, 140), (.45, .50, 140), (.544, .50, 40), (.644, .40, 40)), F): ax.add_patch(Ellipse((x, y), .72, .45, angle=a, fc=col, alpha=.22, lw=0)); ax.add_patch(Ellipse((x, y), .72, .45, angle=a, fc="none", ec=col, lw=1.8))
    for (x, y, ha), (k, n, col) in zip(((.115, .70, "right"), (.33, .815, "center"), (.67, .815, "center"), (.885, .70, "left")), F): ax.text(x, y, n, color=col, fontsize=12.5, weight="bold", ha=ha)
    for bits, (x, y) in POS.items():
        s = [k for b, k in zip(bits, names) if b == "1"]; n = sum(set(c["fields"]) == set(s) for c in C)
        if n: ax.text(x, y, str(n), ha="center", va="center", fontsize=19, weight="bold", color=INK)
        else: t = IDEA.get("+".join(s)); ax.text(x, y, t or "0", ha="center", va="center", fontsize=7.6 if t else 9, color=GAP, linespacing=1.05)
    ax.set_xlim(-.08, 1.22); ax.set_ylim(.05, .86); ax.set_aspect("equal"); ax.set_axis_off()


KIND = [("exact", "exact solution", "#0B6E7F"), ("published calculation", "published calculation", "#7DB6BC"), ("other tool", "other tool", "#B9C2C6"), ("experiment", "experiment", "#FF7A3D")]
def grid(ax):                                               # one row per benchmark, one column per topic; the colours say what it was checked against
    order = {k: i for i, k in enumerate(names)}; rows = sorted(C, key=lambda c: (len(c["fields"]) > 1, [order[f] for f in c["fields"]] if len(c["fields"]) > 1 else [dict(flow=0, solids=1, heat=2, electromagnetics=3)[c["fields"][0]]], c["title"])); x, X, n = 0, {}, len(rows); col = {"Flow": "#3C9A9B", "Solids": "#0B6E7F", "Heat": "#E9571F"}; used = {}
    for g, T in TOPICS.items():
        x0 = x
        for t in T: X[t] = x; x += 1
        k = col.get(g, "#7B5EA7" if g.startswith("Electro") else MUTED); ax.text((x0+x-1)/2, -7.9, g, ha="center", va="bottom", fontsize=11, weight="bold", color=k, linespacing=.95); ax.plot([x0-.4, x-.6], [-7.6]*2, color=k, lw=2.5); x += .6
    W = x-.6
    for i, c in enumerate(rows):
        ax.text(-.9, i, c["title"], ha="right", va="center", fontsize=8.8, color=INK); ax.plot([-.6, W-.4], [i+.5]*2, color="#EEF2F3", lw=.8)
        if i and (len(c["fields"]) > 1) != (len(rows[i-1]["fields"]) > 1) or i and len(c["fields"]) == 1 and c["fields"] != rows[i-1]["fields"]: ax.plot([-16.8, W-.4], [i-.5]*2, color="#9FB0B6", lw=1)
        for t in sorted({t for p in c["checks"] for t in p.get("topics", c["topics"])}):
            q = [w for k, _, w in KIND if any(p.get("compared_with", c["compared_with"]) == k and t in p.get("topics", c["topics"]) for p in c["checks"])]; used[t] = used.get(t, 0)+1
            for m, w in enumerate(q): ax.add_patch(plt.Rectangle((X[t]-.38+.76*m/len(q), i-.36), .76/len(q), .72, fc=w, lw=0))
    for t, a in X.items():
        g = t not in used; ax.text(a, -.9, t, rotation=90, ha="center", va="bottom", fontsize=8.8, color=GAP if g else INK, weight="bold" if g else "normal"); ax.text(a, n+.1, str(used.get(t, 0)), ha="center", va="center", fontsize=9, color=GAP if g else INK, weight="bold")
        if g: ax.add_patch(plt.Rectangle((a-.45, -.6), .9, n+.15, fc="#FDEEE6", lw=0, zorder=0))
    ax.text(-.9, n+.1, "Benchmarks", ha="right", va="center", fontsize=9, weight="bold")
    for m, (_, l, w) in enumerate(KIND): ax.add_patch(plt.Rectangle((m*7.3, n+1.35), .76, .72, fc=w, lw=0)); ax.text(m*7.3+1.05, n+1.72, l, va="center", fontsize=9, color=MUTED)
    ax.set_xlim(-17, W); ax.set_ylim(n+2.3, -10.6); ax.set_axis_off(); return [(t, used.get(t, 0)) for t in X]


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK}); fig, ax = plt.subplots(figsize=(7.4, 4.7)); fig.subplots_adjust(0, 0, 1, 1); venn(ax); fig.savefig(R+"/report/figures/venn.pdf"); fig.savefig(R+"/media/venn.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 10.8)); fig.subplots_adjust(.005, .005, .995, .995); rows = grid(ax); fig.savefig(R+"/report/figures/topics.pdf"); fig.savefig(R+"/media/topics.png", dpi=170); print(len(C), "benchmarks; topics without one:", ", ".join(t for t, n in rows if not n))
