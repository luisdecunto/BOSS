"""Figures of the report, drawn only from benchmarks/*/results and benchmarks/*/data."""
import csv, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); import bloss
B = bloss.B; BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#257de0", "#f47230", "#00b894", "#8a5cc9", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True, "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42})
rd = lambda f: list(csv.DictReader(l for l in open(f"{B}/{f}") if l[0] != "#")); J = lambda c, t, f: json.load(open(f"{B}/{c}/{t}/results/{f}.json")); has = lambda c, t, f: os.path.exists(f"{B}/{c}/{t}/results/{f}.json")
def out(fig, name): os.makedirs(f"{R}/report/figures", exist_ok=True); fig.savefig(f"{R}/report/figures/{name}.pdf"); plt.close(fig)


def error_time():
    """Error against time for every benchmark in which two or more tools were timed on two or more meshes; benchmarks where the mesh hardly changes the error are left out."""
    T = {c: v for c in bloss.cases() if len(v := bloss.tradeoff(c)) > 1}; T = {c: v for c, v in T.items() if max(max(q["error"] for q in L)/max(min(q["error"] for q in L), 1e-9) for L in v.values()) > 1.5}
    if not T: return
    mk = dict(fenicsx=("o", BLUE), code_aster=("s", ORANGE), openfoam=("^", AQUA), getfem=("D", VIOLET), mfem=("v", INK), precice=("P", "#e85aa5"), aphros=("X", "#b0872e"), lammps=("<", "#5b8def"), chrono=(">", "#d14b4b"), calculix=("p", "#2f9e9e")); cols = 5 if len(T) < 21 else 6; rows = -(-len(T)//cols); fig, ax = plt.subplots(rows, cols, figsize=(6.6, min(1.34*rows+.55, 8.3)), constrained_layout=True, squeeze=False); word = lambda s: f"{s:g} s" if s < 60 else f"{s/60:.0f} min" if s < 3600 else f"{s/3600:.0f} h"
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator; import textwrap
    for a, (c, v) in zip(ax.flat, T.items()):
        for t, L in v.items(): m, col = mk[t]; a.plot([q["wall"] for q in L], [100*max(q["error"], 1e-7) for q in L], m+"-", color=col, ms=3.6, lw=1, mec="white", mew=.5)
        a.set_xscale("log"); a.set_yscale("log"); W = [q["wall"] for L in v.values() for q in L]; E = [100*max(q["error"], 1e-7) for L in v.values() for q in L]; f = lambda lo, hi, w: ((lo*hi)**.5/max((hi/lo)**.5*1.35, w), (lo*hi)**.5*max((hi/lo)**.5*1.35, w)); a.set_xlim(*f(min(W), max(W), 4)); a.set_ylim(*f(min(E), max(E), 4)); a.xaxis.set_major_locator(FixedLocator([.1, 1, 10, 60, 600, 3600, 36000])); a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: word(x))); a.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, .01, .1, 1, 10])); a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} %")); a.xaxis.set_minor_locator(NullLocator()); a.yaxis.set_minor_locator(NullLocator()); a.tick_params(labelsize=5.5, length=2); a.set_title(textwrap.fill(bloss.load(c)["title"], 23 if cols == 5 else 20), fontsize=5.8 if cols == 5 else 5, loc="left", color=INK)
    [a.axis("off") for a in ax.flat[len(T):]]; used = [t for t in mk if any(t in v for v in T.values())]; fig.legend([plt.Line2D([], [], marker=mk[t][0], color=mk[t][1], ls="", ms=5) for t in used], [dict(fenicsx="FEniCSx", openfoam="OpenFOAM", getfem="GetFEM", mfem="MFEM", precice="preCICE", aphros="Aphros", lammps="LAMMPS", chrono="Chrono", calculix="CalculiX").get(t, t) for t in used], loc="outside upper center", ncol=8, fontsize=7, columnspacing=1, handletextpad=.2); out(fig, "error_time")


def overview():
    """Largest difference of every benchmark and tool, against the limit of its kind."""
    rows = {}
    for x in bloss.cases():
        c = bloss.load(x)
        for k in c["checks"]:
            e = bloss.evaluate(c, k)
            if e["value"] is not None: rows.setdefault((e["kind"], c["title"]), {}).setdefault(k["tool"], []).append(abs(e["diff"]))
    kinds = ["exact", "published calculation", "other tool", "experiment"]; mk = dict(fenicsx=("o", BLUE, "FEniCSx"), code_aster=("s", ORANGE, "code_aster"), openfoam=("^", AQUA, "OpenFOAM"), getfem=("D", VIOLET, "GetFEM"), mfem=("v", INK, "MFEM"), precice=("P", MUTED, "preCICE"), aphros=("*", "#C93F12", "Aphros"), lammps=("P", "#3C9A9B", "LAMMPS"), chrono=("X", "#FFB347", "Chrono"), calculix=("h", "#5B93B8", "CalculiX"))
    G = [[k for k in rows if k[0] == q] for q in kinds]; fig, ax = plt.subplots(4, 1, figsize=(6.5, 8.7), sharex=True, constrained_layout=True, gridspec_kw=dict(height_ratios=[len(g)+.6 for g in G]))
    for a, q, g in zip(ax, kinds, G):
        a.axvspan(100*bloss.LIMIT[q], 200, color="#f6f6f6", lw=0); a.axvline(100*bloss.LIMIT[q], color=MUTED, lw=1)
        for i, k in enumerate(g):
            for t, d in rows[k].items(): m, col, _ = mk[t]; a.plot(max(100*max(d), 1.2e-3), i, m, color=col, ms=6, mec="white", mew=.8)
        a.set_yticks(range(len(g)), [k[1] for k in g], color=INK, fontsize=7); a.set_ylim(len(g)-.4, -.6); a.set_xscale("log"); a.set_xlim(1e-3, 150); a.set_title(dict(exact="Exact solution (limit 1 %)", experiment="Experiment (limit 10 %)").get(q, "Published calculation (limit 5 %)" if q[0] == "p" else "Another tool (limit 1 %)"), fontsize=9)
    ax[-1].set_xlabel("Largest difference in the benchmark [%]"); ax[-1].set_xticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    fig.legend([plt.Line2D([], [], marker=m, color=c, ls="", ms=6) for m, c, _ in mk.values()], [l for *_, l in mk.values()], loc="outside upper center", ncol=7, fontsize=8, columnspacing=1, handletextpad=.2); out(fig, "overview")


def impact():
    S = {t: J("impact_wilkins1973", t, "summary")["shots"] for t in ("code_aster", "fenicsx") if has("impact_wilkins1973", t, "summary")}; fig, ax = plt.subplots(1, 4, figsize=(6.7, 2.5), sharex=True, sharey=True, constrained_layout=True)
    for a, (m, n) in zip(ax, dict(steel1090="Steel", tantalum="Tantalum", aluminium6061T6="Aluminium", copperOFHC="Copper").items()):
        q = [s for s in S["code_aster"] if s["metal"] == m]; a.plot([s["speed"] for s in q], [s["measured"] for s in q], "o", mfc="none", color=INK, ms=4.5, label="Measured")
        for (t, z), (mk, c, l) in zip(S.items(), (("s", ORANGE, "code_aster"), ("x", BLUE, "FEniCSx"))): p = [s for s in z if s["metal"] == m and s["computed"]]; a.plot([s["speed"] for s in p], [s["computed"] for s in p], mk, color=c, ms=3.2 if mk == "s" else 5, label=l)
        a.set_title(n); a.set_xlabel("Speed [m/s]")
    ax[0].set_xlim(0, 650); ax[0].set_xticks([0, 200, 400, 600]); ax[0].set_ylabel("Final / original length"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3); out(fig, "impact_wilkins1973")


def dam():
    fig, a = plt.subplots(figsize=(4.9, 3.1), constrained_layout=True)
    for n, col in ((1, BLUE), (2, ORANGE)):
        q = np.array([list(r.values()) for r in rd("dambreak_martin1952/data/front.csv") if list(r.values())[0] == str(n)], float); a.errorbar(q[:, 2], q[:, 1], xerr=[q[:, 2]-q[:, 3], q[:, 4]-q[:, 2]], fmt="o", ms=4, mfc="none", color=col, lw=.8); r = J("dambreak_martin1952", "openfoam", f"dam{n}_24"); a.plot(r["T"], r["Z"], color=col, lw=1.6, label=f"OpenFOAM, column height {n}")
    q = J("dambreak_martin1952", "fenicsx", "fxdam1_20"); k = np.array(q["T"]) < 3.05; a.plot(np.array(q["T"])[k], np.array(q["Z"])[k], color=INK, lw=1.4, ls="--", label="FEniCSx, height 1, until it fails"); a.plot([], [], "o", mfc="none", color=INK, ms=4, label="Measured, with scatter")
    a.set_xlim(0, 6.6); a.set_ylim(1, 10); a.set_xlabel("Time (scaled)"); a.set_ylabel("Front position / base width"); a.legend(loc="upper left"); out(fig, "dambreak_martin1952")


def bubble():
    q = rd("bubble_bhaga1981/data/bubble.csv"); fig, a = plt.subplots(figsize=(4.9, 3.1), constrained_layout=True); a.loglog([float(r["M"]) for r in q], [float(r["Re"]) for r in q], "o", mfc="none", color=INK, ms=6, label="Measured")
    for t, p, col, m, l in (("openfoam", "tank_%s_24", AQUA, "^", "OpenFOAM"), ("fenicsx", "fx_%s_22", BLUE, "x", "FEniCSx")): z = [(float(r["M"]), J("bubble_bhaga1981", t, p % r["case"])["Re"]) for r in q if has("bubble_bhaga1981", t, p % r["case"])]; a.loglog(*zip(*z), color=col, marker=m, ms=5, lw=1.4 if t == "openfoam" else 0, mew=1.4, label=l)
    a.set_xlim(2e3, 5e-4); a.set_ylim(1.5, 250); a.set_xlabel("Morton number (thick liquids on the left)"); a.set_ylabel("Reynolds number (rise speed)"); a.legend(loc="upper left"); out(fig, "bubble_bhaga1981")


def thread():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.7])); D = rd("thread_anna2001/data/curves.csv")
    for a, fl, d, runs in ((ax[0], "oil", 3.042, (("oil", "-", "FEniCSx"),)), (ax[1], "SM-1", 1.564, (("sm1", "-", "FEniCSx, polymer at rest at the start"),))):
        q = [list(r.values()) for r in D if list(r.values())[0] == fl]; a.semilogy([float(r[1]) for r in q], [float(r[2])*d for r in q], "o", mfc="none", color=INK, ms=4.5, label="Measured", zorder=5)
        for f, ls, l in runs: r = J("thread_anna2001", "fenicsx", "compare_"+f); t = np.array(r["t"]); k = t >= 0; a.semilogy(t[k], np.array(r["mid"])[k], color=BLUE, ls=ls, lw=1.5, label=l)
        if fl == "oil": r = J("thread_anna2001", "getfem", "compare_oil"); t = np.array(r["t"]); k = np.where((t >= 0) & (t < 5.9))[0][::110]; a.semilogy(t[k], np.array(r["mid"])[k], "x", color=AQUA, ms=5, mew=1.4, label="GetFEM")
        a.set_xlabel("Time / capillary time"); a.legend(loc="lower left"); a.set_ylim(.012, 6)
    ax[0].set_title("Oil"); ax[1].set_title("Polymer solution SM-1"); ax[0].set_ylabel("Diameter at mid-height [mm]"); ax[0].set_xlim(0, 6.5); ax[1].set_xlim(0, 28); out(fig, "thread_anna2001")


def beam():
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.3), constrained_layout=True); T = (("fenicsx", "FEniCSx"), ("code_aster", "code_aster"), ("getfem", "GetFEM"), ("mfem", "MFEM (simple solver)")); mem = dict(fenicsx=1.72, code_aster=1.82, getfem=3.04, mfem=.68)      # memory: measured once, 22 Dec 2026
    for a, v, t in ((ax[0], [J("beam_bending", k, "beam_0.09")["solve_s"] for k, _ in T], "Time to build and solve [s]"), (ax[1], [mem[k] for k, _ in T], "Largest memory [GB]")):
        a.barh([l for _, l in T], v, color=BLUE, height=.55); a.invert_yaxis(); a.set_title(t); a.grid(axis="y", visible=False); a.set_xlim(0, 1.18*max(v)); [a.text(x+.02*max(v), i, f"{x:.3g}", va="center", fontsize=8) for i, x in enumerate(v)]
    ax[1].set_yticklabels([]); out(fig, "beam_bending")


def all_figures(): overview(); error_time(); impact(); dam(); bubble(); thread(); beam()
if __name__ == "__main__": all_figures()
