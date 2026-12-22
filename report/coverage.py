"""Which physics the benchmarks cover: a Venn diagram of the four main fields and a grid of topics. Drawn from `fields` and `topics` in the case files; a single check can have its own `topics`. python report/coverage.py"""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Ellipse
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); import boss
INK, MUTED, GAP = "#0C2730", "#4A5F66", "#C93F12"; F = [("solids", "Solids", "#0B6E7F"), ("flow", "Flow", "#3C9A9B"), ("heat", "Heat", "#FF7A3D"), ("electromagnetics", "Electromagnetics", "#7B5EA7")]
# topics per field; a topic without a benchmark is a gap
TOPICS = {"Flow": ["laminar flow", "turbulence", "compressible flow, shocks", "free surfaces", "bubbles and foam", "complex liquids", "porous media"], "Solids": ["linear elasticity", "shells and buckling", "vibration", "large deformation", "plasticity", "impact", "fracture", "fatigue and creep", "contact and friction"], "Heat": ["conduction", "convection", "melting and freezing", "radiation"], "Electromagnetics": ["waves", "eddy currents", "magnetic forces"], "Not on the Venn": ["mass transport, chemistry", "sound", "grains and particles"]}
IDEA = {"solids+electromagnetics": "magnetic\nforces, piezo", "flow+electromagnetics": "liquid\nmetals", "heat+electromagnetics": "induction,\nmicrowaves", "solids+flow+heat": "hot\nFSI", "flow+heat+electromagnetics": "electric\nmelting"}
POS = {"0001": (.85, .42), "0010": (.68, .72), "0011": (.77, .59), "0100": (.32, .72), "0101": (.71, .30), "0110": (.50, .66), "0111": (.65, .50), "1000": (.14, .42), "1001": (.50, .17), "1010": (.29, .30), "1011": (.39, .24), "1100": (.23, .59), "1101": (.61, .24), "1110": (.35, .50), "1111": (.50, .38)}
C = [boss.load(c) for c in boss.cases()]; known = {t for v in TOPICS.values() for t in v}; names = [f[0] for f in F]
for c in C: assert c.get("fields") and set(c["fields"]) <= set(names), (c["id"], "fields"); assert c.get("topics") and set(c["topics"]) <= known, (c["id"], set(c.get("topics", []))-known)


def venn(ax):
    for (x, y, a), (_, n, col) in zip(((.35, .40, 140), (.45, .50, 140), (.544, .50, 40), (.644, .40, 40)), F): ax.add_patch(Ellipse((x, y), .72, .45, angle=a, fc=col, alpha=.22, lw=0)); ax.add_patch(Ellipse((x, y), .72, .45, angle=a, fc="none", ec=col, lw=1.8))
    for (x, y, ha), (k, n, col) in zip(((.115, .70, "right"), (.33, .815, "center"), (.67, .815, "center"), (.885, .70, "left")), F): ax.text(x, y, n, color=col, fontsize=12.5, weight="bold", ha=ha)
    for bits, (x, y) in POS.items():
        s = [k for b, k in zip(bits, names) if b == "1"]; n = sum(set(c["fields"]) == set(s) for c in C)
        if n: ax.text(x, y, str(n), ha="center", va="center", fontsize=19, weight="bold", color=INK)
        else: t = IDEA.get("+".join(s)); ax.text(x, y, t or "0", ha="center", va="center", fontsize=7.6 if t else 9, color=GAP, linespacing=1.05)
    ax.set_xlim(-.08, 1.22); ax.set_ylim(.05, .86); ax.set_aspect("equal"); ax.set_axis_off()


def grid(ax):
    K = [("exact", "Exact\nsolution"), ("published calculation", "Published\ncalculation"), ("other tool", "Other\ntool"), ("experiment", "Experiment")]; y = 0; col = dict((n, c) for _, n, c in F); rows = []
    for g, T in TOPICS.items():
        ax.text(-3.05, y, g, fontsize=10.5, weight="bold", color=col.get(g, MUTED), va="center"); y += 1
        for t in T:
            has = lambda c, p: t in p.get("topics", c["topics"]); q = [c for c in C if any(has(c, p) for p in c["checks"])]; ax.text(-2.9, y, t, fontsize=9.3, color=INK if q else GAP, va="center"); ax.plot([-.55, 3.45], [y+.5]*2, color="#EEF2F3", lw=.8)
            for i, (k, _) in enumerate(K):
                n = sum(any(p.get("compared_with", c["compared_with"]) == k and has(c, p) for p in c["checks"]) for c in q)
                if n: ax.plot(i, y, "o", ms=8+3.2*n, color=col.get(g, MUTED), alpha=.9, mew=0); ax.text(i, y, str(n), color="white", fontsize=8.5, ha="center", va="center", weight="bold")
            if not q: ax.text(-.42, y, "no benchmark yet", fontsize=8.6, color=GAP, va="center", style="italic")
            rows.append((t, len(q))); y += 1
        y += .35
    for i, (_, l) in enumerate(K): ax.text(i, -1.0, l, ha="center", va="center", fontsize=8.6, color=MUTED)
    ax.set_xlim(-3.1, 3.6); ax.set_ylim(y-.3, -1.7); ax.set_axis_off(); return rows


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK}); fig, ax = plt.subplots(figsize=(7.4, 4.7)); fig.subplots_adjust(0, 0, 1, 1); venn(ax); fig.savefig(R+"/report/figures/venn.pdf"); fig.savefig(R+"/media/venn.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.6, 8.2)); fig.subplots_adjust(.01, .01, .99, .99); rows = grid(ax); fig.savefig(R+"/report/figures/topics.pdf"); fig.savefig(R+"/media/topics.png", dpi=170); print(len(C), "benchmarks; topics without one:", ", ".join(t for t, n in rows if not n))
