"""Pictures and videos of the benchmarks, drawn from the fields of the last run in work/.
python media/draw.py [case ...]     writes benchmarks/<case>/media/: <name>.mp4 (video), <name>.png (picture), <name>.gif (small preview for the README)
Run the benchmark first: python bloss.py run CASE. Needs numpy, scipy, matplotlib and ffmpeg (all in envs/fenicsx.yml). Where an experiment exists, the measurement is drawn on top."""
import csv, glob, json, os, re, subprocess, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap as LSC
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = R+"/work/"; INK, MUTED, MAIN, ACC, PALE = "#0C2730", "#4A5F66", "#0B6E7F", "#FF7A3D", "#EAF3F4"
HEAT = LSC.from_list("heat", ["#EAF3F4", "#FFC896", "#FFA566", "#FF7A3D", "#E9571F", "#C93F12"]); WATER = LSC.from_list("water", ["#FFFFFF", "#0B6E7F"]); FLOW = LSC.from_list("flow", ["#FFFFFF", "#9CC7CC", "#3C9A9B", "#0B6E7F", "#0A3A47"]); BOTH = LSC.from_list("both", ["#0A3A47", "#0B6E7F", "#7DB6BC", "#F4F7F7", "#FFC08A", "#FF7A3D", "#B8370D"])
WAVE = LSC.from_list("wave", ["#0B6E7F", "#9CC7CC", "#FFFFFF", "#FFC896", "#E9571F"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.edgecolor": "#C9D3D6", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 12, "figure.facecolor": "white", "legend.frameon": False})
J = lambda f: json.load(open(f)); table = lambda f: list(csv.DictReader(l for l in open(R+"/benchmarks/"+f) if l[0] != "#"))
DONE = []


class Film:
    """Frames of a figure to mp4, one frame to png, a small gif for the README."""
    def __init__(self, case, name, fps=25, crf=23): self.crf = str(crf); self.d = f"{R}/benchmarks/{case}/media"; os.makedirs(self.d, exist_ok=True); self.f, self.fps, self.p, self.case = f"{self.d}/{name}", fps, None, case
    def add(self, fig, n=1):
        fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]; h, w = a.shape[0]//2*2, a.shape[1]//2*2
        if not self.p: self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", self.crf, "-movflags", "+faststart", self.f+".mp4"], stdin=subprocess.PIPE)
        for _ in range(n): self.p.stdin.write(np.ascontiguousarray(a[:h, :w]).tobytes())
    def close(self, still=None, width=480, fps=10):
        self.p.stdin.close(); assert self.p.wait() == 0
        if still is not None: still.savefig(self.f+".png", dpi=150)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.f+".mp4", "-vf", f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none", self.f+".gif"], check=True); plt.close("all"); DONE.append(self.f)
def picture(case, name, fig): d = f"{R}/benchmarks/{case}/media"; os.makedirs(d, exist_ok=True); fig.savefig(f"{d}/{name}.png", dpi=150); plt.close(fig); DONE.append(f"{d}/{name}")


# OpenFOAM --------------------------------------------------------------------------------------------
def foam(d):
    num = lambda s: np.array(re.search(r"internalField\s+nonuniform List<scalar>\s*\d+\s*\(([^)]*)\)", s)[1].split(), float)
    for t, s in sorted((float(a), a) for a in os.listdir(d) if re.fullmatch(r"[\d.e+-]+", a) and os.path.exists(f"{d}/{a}/alpha.water")): yield t, num(open(f"{d}/{s}/alpha.water").read())


def dambreak_martin1952():
    a, D = .05715, {k: list(foam(f"{W}dambreak_martin1952/openfoam/dam{k}_24")) for k in (1, 2)}; S = {k: J(f"{W}dambreak_martin1952/openfoam/dam{k}_24.json") for k in (1, 2)}; M = {k: np.array([[float(q["Z"]), float(q["T_mean"])] for q in table("dambreak_martin1952/data/front.csv") if q["n2"] == str(k)]) for k in (1, 2)}
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), constrained_layout=True, gridspec_kw=dict(height_ratios=[1.3, 2.3])); film = Film("dambreak_martin1952", "dambreak"); T = np.linspace(0, 6.2, 156); keep = None
    for tt in T:
        for x, k in zip(ax, (1, 2)):
            tr = np.array([np.sqrt(k)*t*np.sqrt(9.81/a) for t, _ in D[k]])+S[k]["shift"]; i = int(np.argmin(abs(tr-tt))); al = D[k][i][1].reshape(-1, 13*24); h = (1.3 if k == 1 else 1.15)*k; x.clear(); x.imshow(al, origin="lower", extent=(0, 13, 0, h), cmap=WATER, vmin=0, vmax=1, aspect="equal", interpolation="bilinear"); m = M[k][np.argsort(M[k][:, 1])]
            if m[0, 1] <= tt <= m[-1, 1]: z = np.interp(tt, m[:, 1], m[:, 0]); x.plot([z, z], [0, .55], color=ACC, lw=2.5); x.text(z+.1, .5, "measured front", color=ACC, fontsize=10, va="center")
            x.set_xlim(0, 11); x.set_ylim(0, h); x.set_yticks(range(int(h)+1)); x.set_title(f"Water column {k} x as high as wide" if k > 1 else "Water column as high as wide"); [x.spines[q].set_visible(False) for q in ("left",)]
        ax[1].set_xlabel("Distance / width of the column"); fig.suptitle(f"Dam break, OpenFOAM against Martin and Moyce (1952)          time {tt:.1f} (scaled)", x=.01, ha="left", fontsize=11, color=MUTED); film.add(fig)
        if abs(tt-3) < .021: fig.savefig(film.f+".png", dpi=150)
    film.close()


def bubble_bhaga1981():
    n = 24; n1, nz = int(1.25*n), 9*n; q = {r["case"]: r for r in table("bubble_bhaga1981/data/bubble.csv")}; C = "abcdef"; F = {c: list(foam(f"{W}bubble_bhaga1981/openfoam/tank_{c}_24")) for c in C}; I = {c: list(map(float, open(f"{W}bubble_bhaga1981/openfoam/tank_{c}_24/case.txt").read().split())) for c in C}; S = {c: J(f"{W}bubble_bhaga1981/openfoam/tank_{c}_24.json") for c in C}
    fig, ax = plt.subplots(1, 6, figsize=(9, 6), constrained_layout=True, sharey=True); film = Film("bubble_bhaga1981", "bubbles"); te = max(F[c][-1][0] for c in C)
    for j, tt in enumerate(np.linspace(0, te, 130)):
        for x, c in zip(ax, C):
            t = np.array([p[0] for p in F[c]]); al = F[c][int(np.argmin(abs(t-tt)))][1][:n1*nz].reshape(nz, n1); x.clear(); x.set_facecolor("#D9E8EA"); x.contourf(np.r_[-(np.arange(n1)[::-1]+.5), np.arange(n1)+.5]/n, (np.arange(nz)+.5)/n, np.c_[al[:, ::-1], al], levels=[-1, .5, 2], colors=["#FFFFFF", MAIN]); x.set_aspect("equal"); x.set_xlim(-1.2, 1.2); x.set_ylim(0, 8.9); x.set_xticks([]); x.set_yticks([]); [x.spines[k].set_visible(False) for k in ("left", "bottom")]
            x.set_title(f"Liquid {c}", fontsize=11); v = I[c][3]; x.set_xlabel(f"measured\n{v*100:.0f} cm/s\ncomputed\n{S[c]['speed']*100:.0f} cm/s", fontsize=10, color=INK)
        fig.suptitle(f"One air bubble of 9.3 cm³, from thick (a) to thin sugar solution (f)          {tt:.2f} s", x=.01, ha="left", fontsize=12); film.add(fig, 1)
        if j == 96: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 20); film.close()


def sloshing_tank():
    s = J(f"{W}sloshing_tank/openfoam/slosh100.json"); D = list(foam(f"{W}sloshing_tank/openfoam/slosh100")); fig, (x, y) = plt.subplots(2, 1, figsize=(7, 6.4), constrained_layout=True, gridspec_kw=dict(height_ratios=[2.6, 1])); film = Film("sloshing_tank", "sloshing"); p = s["period_theory"]; m = J(f"{W}sloshing_tank/mfem/slosh.json")
    for j, (t, al) in enumerate(D[:int(3*p/.02)+2]):
        x.clear(); x.imshow(al.reshape(80, 100), origin="lower", extent=(0, 1, 0, .8), cmap=WATER, vmin=0, vmax=1, interpolation="bilinear"); xx = np.linspace(0, 1, 99); x.plot(xx, .5+.02*np.cos(np.pi*xx)*np.cos(2*np.pi*t/p), color=ACC, lw=1.6, label="Wave theory"); x.set_ylim(.4, .6); x.set_aspect(2.2); x.set_xticks([0, .5, 1]); x.set_yticks([.4, .5, .6]); x.set_ylabel("Height [m]"); x.legend(loc="upper right"); x.set_title("Water swinging in a tank of 1 m (heights enlarged)")
        y.clear(); k = np.array(s["t"]) <= t; y.plot(np.linspace(0, 3*p, 300), .5+.02*np.cos(2*np.pi*np.linspace(0, 3*p, 300)/p), color=ACC, lw=1.4); y.plot(np.array(s["t"])[k], np.array(s["h"])[k], color=MAIN, lw=2, label="OpenFOAM"); k = np.array(m["t"]) <= t; y.plot(np.array(m["t"])[k][::4], np.array(m["h"])[k][::4], "x", color="#7B5EA7", ms=5, label="MFEM, without air"); y.legend(loc="upper right", fontsize=8, ncol=2); y.set_xlim(0, 3*p); y.set_ylim(.474, .526); y.set_xlabel("Time [s]"); y.set_ylabel("At the left wall [m]"); film.add(fig)
        if j == 60: fig.savefig(film.f+".png", dpi=150)
    film.close()


# code_aster ------------------------------------------------------------------------------------------
def gmsh_quads(f):
    L = open(f).read().split("\n"); i = L.index("$Nodes"); n = int(L[i+1]); X = np.array([l.split()[1:3] for l in L[i+2:i+2+n]], float); i = L.index("$Elements"); E = [list(map(int, l.split())) for l in L[i+2:i+2+int(L[i+1])]]; return X, np.array([e[5:9] for e in E if e[1] in (16, 3)])-1


def copper_bar_impact():
    d = J(f"{W}copper_bar_impact/code_aster/bar_field_9.json"); X, Q = gmsh_quads(f"{W}copper_bar_impact/code_aster/bar9.msh"); X = X*1e3; node, cmp = np.array(d["node"]), np.array(d["cmp"]); ax_ = cmp == "DX"; fig, x = plt.subplots(figsize=(5.4, 7), constrained_layout=True); film = Film("copper_bar_impact", "bar"); from matplotlib.collections import PolyCollection
    def state(v):
        U = np.zeros_like(X); v = np.array(v)*1e3; U[node[ax_], 0] = v[ax_]; U[node[~ax_], 1] = v[~ax_]; x_ = X+U; a, b = X[Q], x_[Q]; g = lambda p: np.stack([(p[:, 1]+p[:, 2]-p[:, 0]-p[:, 3])/2, (p[:, 2]+p[:, 3]-p[:, 0]-p[:, 1])/2], 2); F = g(b)@np.linalg.inv(g(a)); e = .5*np.log(np.linalg.eigvalsh(F.transpose(0, 2, 1)@F)); h = np.log(b[:, :, 0].mean(1)/a[:, :, 0].mean(1)); E = np.c_[e, h]; E = E-E.mean(1, keepdims=True); return x_, np.sqrt(2/3*(E**2).sum(1))
    for j, (t, v) in enumerate(zip(d["t"], d["val"])):
        y, e = state(v); x.clear(); P = y[Q]; M = P.copy(); M[:, :, 0] *= -1; c = PolyCollection(np.r_[P, M], array=np.r_[e, e], cmap=HEAT, clim=(0, 2.2), edgecolors="face", lw=.2); x.add_collection(c); x.axhline(0, color=INK, lw=3); x.plot([-6, 6], [21.47]*2, color=MAIN, lw=1.6, ls="--"); x.text(-7.8, 21.9, "final length in four published codes", color=MAIN, fontsize=10); x.set_xlim(-8, 8); x.set_ylim(-.6, 33.5); x.set_aspect("equal"); x.set_xlabel("mm"); x.set_title(f"Copper bar hits a wall at 227 m/s\n{t*1e6:.0f} microseconds"); film.add(fig, 3)
        if j == 0: fig.colorbar(c, ax=x, label="Equivalent strain", shrink=.6)
    film.add(fig, 25); film.close(fig)


# more code_aster ------------------------------------------------------------------------------------
def grid3(d, key="val"):                                    # node coordinates and one displacement array from a field file
    X = np.array(d["xyz"]).reshape(-1, 3); U = np.zeros_like(X); n, c, v = np.array(d["node"]), np.array(d["cmp"]), np.array(d[key]); n = n-n.min(); [U.__setitem__((n[c == q], k), v[c == q]) for k, q in enumerate(("DX", "DY", "DZ"))]; return X, U
def triangles(f): L = open(f).read().split("\n"); i = L.index("$Elements"); return np.array([[int(a) for a in e.split()[5:]] for e in L[i+2:i+2+int(L[i+1])] if e.split()[1] == "2"])-1


def roof_scordelis():
    d = J(f"{W}roof_scordelis/code_aster/roof_field_24.json"); X, U = grid3(d); T = triangles(f"{W}roof_scordelis/code_aster/roof24.msh"); fig = plt.figure(figsize=(8, 5.2)); film = Film("roof_scordelis", "roof"); w = -U[:, 2]; top = w.max()
    for j, a in enumerate(np.r_[np.sin(np.linspace(0, np.pi/2, 45)), np.ones(15)]):
        fig.clear(); x = fig.add_axes([-.08, -.12, 1.06, 1.2], projection="3d"); P = X+20*a*U; C = a*w[T].mean(1)
        for sx in (1, -1):
            for sy in (1, -1): Y = P*[sx, 1, 1]; Y[:, 1] = Y[:, 1] if sy == 1 else 50-Y[:, 1]; s = x.plot_trisurf(Y[:, 0], Y[:, 1], T, Y[:, 2], cmap=HEAT, lw=0, antialiased=False); s.set_array(C); s.set_clim(0, top)
        x.set_xlim(-18, 18); x.set_ylim(0, 50); x.set_zlim(8, 27); x.set_box_aspect((36, 50, 19)); x.set_axis_off(); x.view_init(26, -58); fig.text(.03, .94, "Thin roof under its own weight, code_aster (sag drawn 20 times larger)", fontsize=12); fig.text(.03, .89, f"Sag of the free edge: {a*top:.3f}      published: 0.301      FEniCSx: {J(W+'roof_scordelis/fenicsx/roof_2.json')['sag']:.3f}", color=MUTED); fig.colorbar(s, ax=x, shrink=.5, pad=0, label="Sag"); film.add(fig)
    film.add(fig, 15); film.close(fig)


def plate_vibration_buckling():
    d = J(f"{W}plate_vibration_buckling/code_aster/fields_modes_48.json"); f = J(f"{W}plate_vibration_buckling/code_aster/shells_48.json"); X = np.array(d["xyz"]).reshape(-1, 3); T = triangles(f"{W}plate_vibration_buckling/code_aster/plate48.msh"); n = np.array(d["node"]); n = n-n.min(); fig = plt.figure(figsize=(9, 5.4)); film = Film("plate_vibration_buckling", "plate"); M = []
    for m in d["modes"]: z = np.zeros(len(X)); z[n] = m; M.append(z/np.abs(z).max())
    for j, p in enumerate(np.linspace(0, 4*np.pi, 81)[:-1]):
        fig.clear()
        for k, z in enumerate(M):
            x = fig.add_axes([.01+.33*(k % 3), .46-.45*(k//3), .33, .46], projection="3d"); h = .16*z*np.sin(p+.5); s = x.plot_trisurf(X[:, 0], X[:, 1], T, h, cmap=BOTH, lw=0, antialiased=False); s.set_clim(-.16, .16); x.set_zlim(-.25, .25); x.set_axis_off(); x.view_init(32, -55); fig.text(.05+.33*(k % 3), .895-.45*(k//3), f"{f['freq'][k]:.1f} Hz   (exact {f['freq_exact'][k]:.1f})", fontsize=10, color=MUTED)
        fig.text(.03, .955, "First six vibrations of a thin steel plate held at its edges, code_aster", fontsize=12); film.add(fig)
        if j == 6: fig.savefig(film.f+".png", dpi=150)
    film.close()


def strip_elastica():
    from scipy.integrate import solve_bvp
    d = J(f"{W}strip_elastica/code_aster/fields_strip.json"); X = np.array(d["xyz"]).reshape(-1, 3); n, c = np.array(d["node"]), np.array(d["cmp"]); n = n-n.min(); line = np.where(np.abs(X[:, 1]-X[:, 1].min()) < 1e-6)[0]; line = line[np.argsort(X[line, 0])]; gd = J(f"{W}strip_elastica/getfem/strip_40_2.json"); gl = {round(t, 6): np.array(v) for t, v in zip([0.]+gd["t"], [0*np.array(gd["line"][0])]+gd["line"])}; gs = np.array(gd["s"]); fig, x = plt.subplots(figsize=(7.4, 6), constrained_layout=True); film = Film("strip_elastica", "strip"); S = []; old = None
    for t, v in zip(d["t"], d["val"]):
        v = np.array(v); U = np.zeros((len(X), 2)); U[n[c == "DX"], 0] = v[c == "DX"]; U[n[c == "DZ"], 1] = v[c == "DZ"]; p = d["P"]*t; g = np.linspace(0, 10, 101); q = solve_bvp(lambda s, y: np.vstack([y[1], -p*np.cos(y[0])/d["EI"], np.cos(y[0]), np.sin(y[0])]), lambda a, b: np.array([a[0], b[1], a[2], a[3]]), g if old is None else old.x, np.vstack([np.zeros(101), np.zeros(101), g, 0*g]) if old is None else old.y, tol=1e-7, max_nodes=20000); old = q; S.append((t, X[line, 0]+U[line, 0], U[line, 1], q.sol(np.linspace(0, 10, 200))))
    for a, b in zip(S[:-1], S[1:]):
        for k in np.linspace(0, 1, 5)[:-1] if a is not S[-2] else np.linspace(0, 1, 5):
            m = lambda i: a[i]*(1-k)+b[i]*k; x.clear(); [x.plot(s[1], s[2], color="#CFE0E3", lw=2) for s in S if s[0] <= a[0]]; e = m(3); x.plot(e[2], e[3], color=ACC, lw=6, alpha=.45, solid_capstyle="round", label="Exact curve"); x.plot(m(1), m(2), "o-", color=MAIN, lw=2, ms=4, label="code_aster (shell)"); q0, q1 = gl.get(round(a[0], 6)), gl.get(round(b[0], 6)); x.plot(gs[::8]+((1-k)*q0+k*q1)[::8, 0], ((1-k)*q0+k*q1)[::8, 1], "x", color=INK, ms=9, mew=1.8, label="GetFEM (solid)") if q0 is not None and q1 is not None else None; x.add_patch(plt.Rectangle((-.5, -1.2), .5, 2.4, color="#C9D3D6")); x.annotate("", (m(1)[-1], m(2)[-1]+1.3*m(0)+.01), (m(1)[-1], m(2)[-1]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6)); x.set_xlim(-.6, 10.6); x.set_ylim(-1.3, 8.6); x.set_aspect("equal"); x.legend(loc="upper left"); x.set_title("Strip bent by a force at its end"); film.add(fig)
    film.add(fig, 20); film.close(fig)


def tube_plastic_thermal():
    d = J(f"{W}tube_plastic_thermal/code_aster/tube_20.json"); f = J(f"{W}tube_plastic_thermal/fenicsx/tube_20.json"); sy = 2.5e8; fig, (x, y) = plt.subplots(1, 2, figsize=(9.4, 3.9), constrained_layout=True); u, p = np.array(d["u"])*1e3, np.array(d["p"])/1e6; x.axhline(d["collapse_exact"]/1e6, color=ACC, lw=1.8, label="Exact collapse pressure"); x.plot(u, p, color=MAIN, lw=2.2, label="code_aster"); x.plot(np.array(f["u"][::3])*1e3, np.array(f["p"][::3])/1e6, "x", color=INK, ms=6, mew=1.5, label="FEniCSx"); x.set_xlabel("Inner wall pushed outwards [mm]"); x.set_ylabel("Pressure [MPa]"); x.legend(loc="lower right"); x.set_title("Thick steel tube yields through its whole wall"); x.set_ylim(0, 230)
    r = np.array(d["r"]); o = np.argsort(r); E, nu, al, dT = 2.1e11, .3, 1.2e-5, 100.; q = E*al*dT/(2*(1-nu)*np.log(2)); g = np.linspace(1, 2, 200); y.plot(g, q*(1-np.log(2/g)-1/3*(1+4/g**2)*np.log(2))/1e6, color=ACC, lw=6, alpha=.45, label="Exact"); y.plot(r[o], np.array(d["hoop"])[o]/1e6, "o", color=MAIN, ms=4, label="code_aster"); y.plot(f["r"][::5], np.array(f["hoop"][::5])/1e6, "x", color=INK, ms=6, mew=1.5, label="FEniCSx"); y.axhline(0, color="#C9D3D6", lw=1); y.set_xlabel("Radius [m]"); y.set_ylabel("Hoop stress [MPa]"); y.set_title("Hot inside, cold outside (100 degrees)"); y.legend(loc="lower right"); picture("tube_plastic_thermal", "tube", fig)


def crack_centre():
    d = J(f"{W}crack_centre/code_aster/fields_crack.json"); X, Q = gmsh_quads(f"{W}crack_centre/code_aster/crack20.msh"); s = np.zeros(len(X)); n = np.array(d["node"]); s[n-n.min()] = np.array(d["s"])/1e8; U = np.zeros_like(X); m, c, v = np.array(d["dnode"]), np.array(d["cmp"]), np.array(d["d"]); m = m-m.min(); U[m[c == "DX"], 0] = v[c == "DX"]; U[m[c == "DY"], 1] = v[c == "DY"]; from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 5.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.15])); film = Film("crack_centre", "crack")
    for j, a in enumerate(np.r_[np.sin(np.linspace(0, np.pi/2, 40)), np.ones(15)]):
        P = (X+150*a*U)[Q]; A = np.concatenate([P*[i, k] for i in (1, -1) for k in (1, -1)]); C = np.tile(a*s[Q].mean(1), 4)
        for x, L in zip(ax, ((1.08, 1.6), (.28, .3))):
            x.clear(); x.set_facecolor("white"); col = PolyCollection(A, array=C, cmap=HEAT, clim=(0, 4), edgecolors="face", lw=.2); x.add_collection(col); o = .5 if L[0] < 1 else 0; x.set_xlim(o-L[0], o+L[0]); x.set_ylim(-L[1], L[1]); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); [q.set_visible(False) for q in x.spines.values()]
        ax[0].set_title("Plate with a crack, pulled up and down"); ax[1].set_title("Close to the crack tip")
        if j == 0: fig.colorbar(col, ax=ax, label="Stress / applied stress", extend="max", shrink=.7)
        film.add(fig)
    film.close(fig)


# FEniCSx and GetFEM ----------------------------------------------------------------------------------
def impact_wilkins1973():
    from matplotlib.collections import PolyCollection
    S = (("steel1090", 252, "Steel, 252 m/s"), ("tantalum", 202, "Tantalum, 202 m/s"), ("aluminium6061T6", 373, "Aluminium, 373 m/s"), ("copperOFHC", 183, "Copper, 183 m/s")); D = [np.load(f"{W}impact_wilkins1973/fenicsx/fields_{m}_{u}.npz") for m, u, _ in S]; fig, ax = plt.subplots(1, 4, figsize=(9.4, 5.2), constrained_layout=True, sharey=True); film = Film("impact_wilkins1973", "impact")
    for j in range(80):
        for x, d, (_, _, n) in zip(ax, D, S):
            i = min(j, len(d["t"])-1); P = d["x"][i][d["cells"][:, [0, 1, 3, 2]]]*1e3; M = P*[-1, 1]; e = d["e"][i]; x.clear(); c = PolyCollection(np.r_[P, M], array=np.r_[e, e], cmap=HEAT, clim=(0, 1.6), edgecolors="face", lw=.2); x.add_collection(c); x.axhline(0, color=INK, lw=3); L = float(d["measured"])*23.47; x.plot([-7, 7], [L, L], color=MAIN, lw=1.8, ls="--"); x.text(0, L+.4, "measured", color=MAIN, ha="center", fontsize=10); x.set_xlim(-8, 8); x.set_ylim(-.5, 24.5); x.set_aspect("equal"); x.set_title(f"{n}\n{d['t'][i]*1e6:.0f} microseconds", fontsize=10.5); x.set_xticks([]); x.set_yticks([0, 10, 20]); x.spines["bottom"].set_visible(False)
        ax[0].set_ylabel("Height [mm]")
        if j == 0: fig.colorbar(c, ax=ax, label="Plastic strain", extend="max", shrink=.6)
        film.add(fig)
    film.add(fig, 25); film.close(fig)


def cavity_resonance():
    d = np.load(f"{W}cavity_resonance/fenicsx/fields_cavity.npz"); r = J(f"{W}cavity_resonance/fenicsx/cavity_12_2.json"); fig, ax = plt.subplots(2, 3, figsize=(9, 5.2), constrained_layout=True)
    for i, (x, E) in enumerate(zip(ax.flat, d["E"])): A = E.mean(2); x.imshow((A/A.max()).T, origin="lower", extent=(0, 1, 0, .8), cmap=HEAT, vmin=0, vmax=1, interpolation="bicubic"); x.set_xticks([]); x.set_yticks([]); x.set_title(f"k² = {r['eigenvalues'][i]:.3f}   exact {r['exact'][i]:.3f}", fontsize=10.5); [q.set_visible(False) for q in x.spines.values()]
    fig.suptitle("Strength of the electric field in a metal box, first six resonances, seen from above (FEniCSx)", x=.01, ha="left", fontsize=12); picture("cavity_resonance", "resonances", fig)


def split6(t): return np.vstack([t[:, [0, 5, 4]], t[:, [5, 1, 3]], t[:, [4, 3, 2]], t[:, [5, 3, 4]]])
def eddy_current_bar():
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}eddy_current_bar/fenicsx/fields_coil.npz"); X, A, t, ta = d["x"]*1e3, d["xa"]*1e3, split6(d["t"]), split6(d["ta"]); fig, x = plt.subplots(figsize=(6.4, 6.6), constrained_layout=True); film = Film("eddy_current_bar", "induction"); lev = np.linspace(d["flux"].min(), d["flux"].max(), 22)
    for k in range(len(d["T"])):
        x.clear()
        for s in (1, -1): x.tricontour(Tr(s*A[:, 0], A[:, 1], ta), d["flux"], levels=lev, colors="#9CC7CC", linewidths=.8, linestyles="solid"); im = x.tripcolor(Tr(s*X[:, 0], X[:, 1], t), d["T"][k], cmap=HEAT, vmin=20, vmax=280, shading="gouraud"); [x.add_patch(plt.Circle((s*a*1e3, z*1e3), float(d["rc"])*1e3, color=MAIN)) for a, z in d["turns"]]
        x.set_xlim(-62, 62); x.set_ylim(-66, 66); x.set_aspect("equal"); x.set_axis_off(); x.set_title(f"Coil heats a steel bar, 4 kW at 5 kHz          {(k+1)*.25:4.1f} s")
        if k == 0: fig.colorbar(im, ax=x, label="Temperature [°C]", shrink=.6)
        film.add(fig, 2)
    film.add(fig, 15); film.close(fig)


def pores_sangani1982():
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}pores_sangani1982/fenicsx/fields_pores.npz"); r = J(f"{W}pores_sangani1982/fenicsx/pores_permeability.json"); g_ = J(f"{W}pores_sangani1982/getfem/pores.json"); C = (.1, .3, .5, .7); fig, ax = plt.subplots(1, 4, figsize=(9.6, 3.1), constrained_layout=True)
    for x, c in zip(ax, C):
        X, s = d[f"x{c}"], d[f"s{c}"]; x.set_facecolor("#C9D3D6")
        for i in (0, 1):
            for k in (0, 1): im = x.tripcolor(Tr(X[:, 0]+i, X[:, 1]+k, d[f"t{c}"]), s/s.max(), cmap=FLOW, vmin=0, vmax=1, shading="gouraud"); x.add_patch(plt.Circle((i+.5, k+.5), np.sqrt(c/np.pi), color="#C9D3D6"))
        q = [a for a in r if a["solid"] == c][0]; x.set_xlim(0, 2); x.set_ylim(0, 2); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); x.set_title(f"{100*c:.0f} % solid\nFEniCSx {q['drag']:.5g}, GetFEM {[a for a in g_ if a['solid'] == c][0]['drag']:.5g}\npaper {q['ref']:.5g}", fontsize=9); [a.set_visible(False) for a in x.spines.values()]
    fig.colorbar(im, ax=ax, label="Speed / highest speed", shrink=.85); picture("pores_sangani1982", "pores", fig)


def viscoelastic_cylinder():
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}viscoelastic_cylinder/fenicsx/fields_visco.npz"); X, T, n = d["x"], d["tri"], len(d["x"]); F = Tr(np.r_[X[:, 0], X[:, 0]], np.r_[X[:, 1], -X[:, 1]], np.vstack([T, T+n])); fig, x = plt.subplots(figsize=(9.4, 4), constrained_layout=True); film = Film("viscoelastic_cylinder", "viscoelastic"); W_ = d["wi"]
    for j, w in enumerate(np.linspace(W_[0], W_[-1], 90)):
        i = min(np.searchsorted(W_, w, side="right")-1, len(W_)-2); a = (w-W_[i])/(W_[i+1]-W_[i]); s = d["s"][i]*(1-a)+d["s"][i+1]*a; x.clear(); im = x.tripcolor(F, np.r_[s, s], cmap=HEAT, vmin=0, vmax=20, shading="gouraud"); x.add_patch(plt.Circle((0, 0), 1, color=MAIN)); x.set_xlim(-3.4, 7); x.set_ylim(-2, 2); x.set_aspect("equal"); x.set_axis_off(); x.set_title(f"Elastic liquid flows past a cylinder from left to right.   Weissenberg number {w:.2f}")
        if j == 0: fig.colorbar(im, ax=x, label="Stress of the polymer", extend="max", shrink=.7)
        film.add(fig)
    film.add(fig, 20); film.close(fig)


def flag_steady():
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}flag_steady/fenicsx/fields_flag.npz"); X, u, v = d["x"], d["u"], d["v"]; g = 20; Y = X+u*g; fig, x = plt.subplots(figsize=(9.6, 3.1), constrained_layout=True); im = x.tripcolor(Tr(Y[:, 0], Y[:, 1], d["tri"]), np.linalg.norm(v, axis=1), cmap=FLOW, shading="gouraud"); b = (X[:, 0] > .24) & (X[:, 0] < .601) & (np.abs(X[:, 1]-.2) < .0101); e = [np.where(b & (np.abs(X[:, 1]-y) < 1e-6))[0] for y in (.19, .21)]; P = np.vstack([Y[k[np.argsort(X[k, 0])]] for k in e[:1]]+[Y[k[np.argsort(-X[k, 0])]] for k in e[1:]]); x.fill(P[:, 0], P[:, 1], color=ACC); x.add_patch(plt.Circle((.2, .2), .05, color="#C9D3D6")); x.set_xlim(0, 1.5); x.set_ylim(0, .41); x.set_aspect("equal"); x.set_axis_off(); x.set_title(f"Slow flow bends an elastic beam behind a cylinder (bending drawn {g} times larger)"); fig.colorbar(im, ax=x, label="Speed [m/s]", shrink=.8); picture("flag_steady", "flag_steady", fig)


def flag_coupled():
    from matplotlib.tri import Triangulation as Tr
    w = f"{W}flag_steady/precice/"; F, B, M = np.load(w+"fields_liquid.npz"), np.load(w+"fields_beam.npz"), np.load(w+"beam.npz"); h = np.array(J(w+"beam.json")["history"]); q = np.array(J(w+"liquid.json")["history"]); g = 20; fig = plt.figure(figsize=(12, 5.6)); x = fig.add_axes([.02, .5, .9, .4]); P = F["x"]+g*F["u"]; im = x.tripcolor(Tr(P[:, 0], P[:, 1], F["tri"]), np.linalg.norm(F["v"], axis=1), cmap=FLOW, shading="gouraud"); from scipy.spatial import cKDTree; Q = M["x"]+g*B["u"][cKDTree(B["x"]).query(M["x"])[1]]; x.tripcolor(Tr(Q[:, 0], Q[:, 1], M["c"]), np.zeros(len(M["c"])), cmap=LSC.from_list("o", [ACC, ACC])); x.add_patch(plt.Circle((.2, .2), .05, color="#C9D3D6")); x.set_xlim(0, 1.5); x.set_ylim(0, .41); x.set_aspect("equal"); x.set_axis_off(); x.set_title(f"One flag, two tools: FEniCSx calculates the liquid, GetFEM the beam (bending drawn {g} times larger)"); fig.colorbar(im, ax=x, label="Speed [m/s]", shrink=.85, pad=.01)
    n = np.arange(1, len(h)+1)
    for k, (y, r, t) in enumerate(((1e3*h[:, 1], .82088, "Deflection of the tip [mm]"), (q[:, 0], 14.294, "Drag [N/m]"), (q[:, 1], .76375, "Lift [N/m]"))): a = fig.add_axes([.06+.32*k, .1, .25, .29]); a.axhline(r, color=ACC, lw=6, alpha=.4, label="Published"); a.plot(n, y, "o-", color=MAIN, label="preCICE"); a.set_xticks(n); a.set_xlabel("Round of exchange"); a.set_title(t, fontsize=11.5); d = max(np.ptp(y), .02*r); a.set_ylim(min(y.min(), r)-.25*d, max(y.max(), r)+.25*d); k == 0 and a.legend(fontsize=9)
    picture("flag_steady", "coupled", fig)


def coupled_heat():
    a, b = (np.load(f"{W}coupled_heat/precice/fields_{k}_fine.npz") for k in ("left", "right")); fig, x = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True); lo, hi = min(a["u"].min(), b["u"].min()), max(a["u"].max(), b["u"].max()); L = np.linspace(lo, hi, 15); im = [x.tricontourf(d["x"][:, 0], d["x"][:, 1], d["u"], levels=L, cmap=HEAT) for d in (a, b)][0]; x.axvline(1, color=INK, lw=2, ls="--"); x.set_xlim(0, 2); x.set_ylim(0, 1); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); x.text(.5, 1.03, "FEniCSx", ha="center", color=MAIN, fontsize=12); x.text(1.5, 1.03, "GetFEM", ha="center", color=MAIN, fontsize=12); x.set_title("One plate, two tools: preCICE passes temperature and heat across the dashed line", pad=24); fig.colorbar(im, ax=x, label="Temperature", shrink=.7); picture("coupled_heat", "coupled", fig)


def beam_bending():
    d = np.load(f"{W}beam_bending/fenicsx/fields_beam_0.125.npz"); L = open(f"{W}beam_bending/fenicsx/beam_0.125.msh").read().split("\n"); i = L.index("$Nodes"); n = int(L[i+1]); X = np.array([l.split()[1:4] for l in L[i+2:i+2+n]], float); i = L.index("$Elements"); T = np.array([[int(a) for a in e.split()[5:9]] for e in L[i+2:i+2+int(L[i+1])] if e.split()[1] == "11"])-1; from scipy.spatial import cKDTree; from collections import Counter
    U = d["u"][cKDTree(d["x"]).query(X)[1]]; F = np.vstack([T[:, k] for k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]); K = np.sort(F, 1); _, ix, ct = np.unique(K, axis=0, return_index=True, return_counts=True); F = F[ix[ct == 1]]; fig = plt.figure(figsize=(8.4, 4.4)); film = Film("beam_bending", "beam")
    for j, a in enumerate(np.r_[np.sin(np.linspace(0, np.pi/2, 40)), np.ones(15)]):
        fig.clear(); x = fig.add_axes([-.1, -.25, 1.15, 1.45], projection="3d"); P = X+12*a*U; s = x.plot_trisurf(P[:, 0], P[:, 1], F, P[:, 2], cmap=HEAT, lw=.15, edgecolor="#0C273055", antialiased=True); s.set_array(-a*U[F, 2].mean(1)); s.set_clim(0, .096); x.set_xlim(0, 5); x.set_ylim(-1, 2); x.set_zlim(-1.4, 1.2); x.set_box_aspect((5, 3, 2.6)); x.set_axis_off(); x.view_init(18, -62); fig.text(.03, .93, "3D beam under its own weight: the test for speed and memory (bending drawn 12 times larger)", fontsize=11.5); film.add(fig)
    film.close(fig)


def soft_contact_friction():
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}soft_contact_friction/getfem/getfem_nu49_coarse_frames.npz"); fig, x = plt.subplots(figsize=(9.4, 4.2), constrained_layout=True); film = Film("soft_contact_friction", "contact"); N = len(d["u1"]); top = np.percentile(np.r_[d["e1"].ravel(), d["e2"].ravel()], 99.5)
    for j in range(N):
        x.clear()
        for i in (1, 2): P = d[f"p{i}"]+d[f"u{i}"][j]; t = d[f"t{i}"]; t = t if t.shape[1] == 3 else t.T; im = x.tripcolor(Tr(P[0], P[1], t), d[f"e{i}"][j], cmap=HEAT, vmin=0, vmax=top, shading="gouraud")
        x.set_xlim(-2.6, 3.6); x.set_ylim(-1.6, 1.1); x.set_aspect("equal"); x.set_axis_off(); x.set_title("Soft half cylinder pressed into a soft slab, then dragged with friction (GetFEM)")
        if j == 0: fig.colorbar(im, ax=x, label="Strain", extend="max", shrink=.7)
        film.add(fig, 3)
        if j == N*3//4: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 15); film.close()


def melting_wax():
    import glob
    from matplotlib.tri import Triangulation as Tr
    d = np.load(f"{W}melting_wax/fenicsx/fields_melt_112_0.5_0.002_1e-14_0.01.npz"); M = [(float(q["time"]), float(q["y"]), float(q["x"])) for q in table("melting_wax/data/front_okada1984.csv")]; fig, ax = plt.subplots(1, 2, figsize=(9, 4.6), constrained_layout=True, sharey=True); film = Film("melting_wax", "melting"); X, xy, y = d["x"], d["xy"], d["y"]; tri = Tr(xy[:, 0], xy[:, 1]); top = d["s"].max(); N = len(d["t"]); mm = 15
    for j in range(N):
        t, T, f = d["t"][j], d["T"][j], np.r_[d["f"][j]]; s = np.array(d["s"][j]); solid = xy[:, 0] > np.interp(xy[:, 1], y, f)
        for k, x in enumerate(ax):
            x.clear(); im = x.pcolormesh(X*mm, y*mm, T, cmap=HEAT, vmin=0, vmax=1, shading="gouraud") if k == 0 else x.tripcolor(Tr(xy[:, 0]*mm, xy[:, 1]*mm, tri.triangles), np.where(solid, 0, s), cmap=FLOW, vmin=0, vmax=top, shading="gouraud"); x.fill_betweenx(y*mm, f*mm, mm, color="#E7ECEE"); x.plot(f*mm, y*mm, color=INK, lw=1.8)
            for q in (40, 79):
                if t >= q-1e-6: P = np.array([(a[2], a[1]) for a in M if a[0] == q])*mm; x.plot(P[:, 0], P[:, 1], "o", mfc="none", mec=ACC if k else MAIN, ms=5, alpha=1 if q == 79 or t < 60 else .45); k == 0 and x.text(P[-1, 0], 15.25, f"measured, {q*22.5/60:.0f} min", ha="center", color=MAIN, fontsize=9)
            x.set_xlim(0, mm); x.set_ylim(0, mm); x.set_aspect("equal"); x.set_xlabel("mm"); x.set_xticks([0, 5, 10, 15]); x.set_yticks([0, 5, 10, 15]); x.text(14.5, .8, "solid wax", ha="right", color=MUTED)
            if j == 0: fig.colorbar(im, ax=x, shrink=.75, label=("Temperature, 0 = melting point", "Flow speed of the melt")[k])
        fig.suptitle(f"Wax melts from the hot left wall, FEniCSx against the experiment of Okada (1984)          {t*22.5/60:4.1f} min", x=.01, ha="left", fontsize=11.5); film.add(fig, 2)
    film.add(fig, 25); film.close(fig)


def foam_drainage():
    sys.path.insert(0, R+"/benchmarks/foam_drainage"); import exact
    d = np.load(f"{W}foam_drainage/fenicsx/fields_foam.npz"); fig, (x, y) = plt.subplots(1, 2, figsize=(8.4, 5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 3])); film = Film("foam_drainage", "drainage"); X = d["x"]; im = None
    for j, t in enumerate(d["t"]):
        a = d["a"][j]; x.clear(); y.clear(); im = x.imshow(np.repeat(np.interp(np.linspace(0, 20, 400), X, a)[:, None], 60, 1), extent=(0, 3, 20, 0), cmap=WATER, vmin=0, vmax=1.15, aspect="auto"); x.set_xticks([]); x.set_ylabel("Depth"); x.set_title("Foam column"); y.plot(exact.front(X, t), X, color=ACC, lw=7, alpha=.45, label="Exact"); y.plot(a, X, color=MAIN, lw=2, label="FEniCSx"); y.set_xlim(-.03, 1.1); y.set_ylim(20, 0); y.set_xlabel("Liquid content (scaled)"); y.legend(loc="lower right"); y.set_title(f"Liquid runs down into dry foam          time {t:4.1f}"); film.add(fig)
    film.add(fig, 20); film.close(fig)


def foam_rising_yazhgur2016():
    from matplotlib.colors import LogNorm
    d = np.load(f"{W}foam_rising_yazhgur2016/fenicsx/fields_rise_0.3.npz"); D = table("foam_rising_yazhgur2016/data/measured.csv"); N = (("SDS12_10", "Soap\n10 ml/min", MAIN), ("SDS12_30", "Soap\n30 ml/min", ACC), ("SDS12_DOH3_10", "With dodecanol\n10 ml/min", "#7B5EA7")); fig = plt.figure(figsize=(9.4, 5.6), constrained_layout=True); g = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, .25, 4.4]); A = [fig.add_subplot(g[i]) for i in range(3)]; cb = fig.add_subplot(g[3]); y = fig.add_subplot(g[4]); film = Film("foam_rising_yazhgur2016", "rising"); LIQ = LSC.from_list("liq", ["#FFFFFF", "#D6E7EA", "#7DB6BC", "#0B6E7F", "#0A3A47"]); norm = LogNorm(.0008, .26); T = max(d[n+"_t"][-1] for n, _, _ in N); zz = np.linspace(0, .3, 600)
    for j, t in enumerate(np.linspace(0, T, 130)):
        y.clear()
        for x, (n, l, c) in zip(A, N):
            k = min(np.searchsorted(d[n+"_t"], t), len(d[n+"_t"])-1); h, e = float(d[n+"_h"][k]), d[n+"_e"][k]; v = np.interp(zz, d[n+"_x"]*h, e); v[zz > h] = np.nan; x.clear(); im = x.imshow(np.repeat(v[:, None], 40, 1), origin="lower", extent=(0, 2.5, 0, 30), cmap=LIQ, norm=norm, aspect="equal"); x.fill_between([0, 2.5], -2, 0, color="#0A3A47"); x.plot([0, 0, 2.5, 2.5], [30, -2, -2, 30], color=MUTED, lw=1.5); x.plot([0, 2.5], [h*100]*2, color=INK, lw=1); x.set_xlim(-.2, 2.7); x.set_ylim(-2.2, 30.5); x.set_xticks([]); x.set_title(l, fontsize=10, color=c); [s.set_visible(False) for s in x.spines.values()]; x.set_yticks([0, 10, 20, 30] if x is A[0] else [])
            y.plot(100*e, d[n+"_x"]*h*100, color=c, lw=2.2); M = np.array([(100*float(q["liquid"]), 100*float(q["z_m"])) for q in D if q["run"] == n]); y.plot(M[:, 0], M[:, 1], "o", mfc="white", mec=c, ms=6, mew=1.6)
        A[0].set_ylabel("Height [cm]"); y.plot([], [], color=MUTED, lw=2.2, label="FEniCSx"); y.plot([], [], "o", mfc="white", mec=MUTED, mew=1.6, label="Measured (steady foam)"); y.set_xscale("log"); y.set_xlim(.05, 30); y.set_ylim(0, 30); y.set_xticks([.1, 1, 10], ["0.1", "1", "10"]); y.set_xlabel("Liquid in the foam [%]"); y.legend(loc="upper right"); fig.suptitle(f"Foam forms at the bottom, climbs and drains          {t/60:4.1f} min", x=.01, ha="left", fontsize=12)
        if j == 0: fig.colorbar(im, cax=cb); cb.set_yticks([.001, .01, .1], ["0.1 %", "1 %", "10 %"])
        film.add(fig)
    g = J(f"{W}foam_rising_yazhgur2016/getfem/rise_80_0.3.json")
    for i, (n, l, c) in enumerate(N): y.plot(100*np.interp(np.linspace(.02, .2, 10), g[n]["zz"], g[n]["growing"]), 100*np.linspace(.02, .2, 10), "x", color=INK, ms=6, mew=1.6, label="GetFEM" if i == 0 else None)
    y.legend(loc="upper right"); film.add(fig, 35); fig.savefig(film.f+".png", dpi=150); film.close()


def crack_kalthoff2000():
    S = (("12.8", "12.8 m/s", "real plate: no damage"), ("22.4", "22.4 m/s", "real plate: crack at 70 degrees"), ("32.5", "32.5 m/s", "real plate: crack at 70 degrees"), ("71.8", "71.8 m/s", "real plate: straight shear band")); D = [np.load(f"{W}crack_kalthoff2000/fenicsx/fields_plate_{k}_256.npz") for k, _, _ in S]; o = np.lexsort((D[0]["x"][:, 0].round(6), D[0]["x"][:, 1].round(6))); m = int(len(o)**.5); g = lambda a: a[o].reshape(m, m); D = [dict(t=d["t"], d=d["d"], v=d["v"]) for d in D]
    fig, ax = plt.subplots(1, 4, figsize=(10.4, 3.7), constrained_layout=True); film = Film("crack_kalthoff2000", "crack"); n = len(D[0]["t"]); q = np.linspace(0, 100, m)
    for j in range(n):
        for x, d, (_, a, b), sp in zip(ax, D, S, (12.8, 22.4, 32.5, 71.8)):
            i = min(j, len(d["t"])-1); x.clear(); im = x.imshow(g(d["v"][i])/sp, origin="lower", extent=(0, 100, 0, 100), cmap=FLOW, vmin=0, vmax=1, interpolation="bilinear"); c = g(d["d"][i]); c.max() > .75 and x.contourf(q, q, c, levels=[.75, 1.5], colors=[ACC]); x.plot([0, 50], [25.2, 25.2], color=INK, lw=2); x.annotate("", (0, 12), (-13, 12), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.2)); x.set_xlim(-14, 101); x.set_ylim(-1, 101); x.set_aspect("equal"); x.set_axis_off(); x.set_title(a+"\n"+b, fontsize=9.5)
        fig.suptitle(f"A projectile hits a notched steel plate (upper half shown), FEniCSx          {D[0]['t'][min(j, n-1)]*1e6:3.0f} microseconds", x=.01, ha="left", fontsize=11.5)
        if j == 0: fig.colorbar(im, ax=ax, label="Speed / projectile speed", shrink=.75)
        film.add(fig, 2)
    film.add(fig, 25); film.close(fig)


def bubble_raft():
    a, o = (np.load(f"{W}bubble_raft/{k}/fields_raft.npz") for k in ("aphros", "openfoam")); fig, ax = plt.subplots(1, 2, figsize=(9, 5.3), constrained_layout=True); film = Film("bubble_raft", "raft"); from matplotlib.collections import LineCollection; T = np.arange(0, min(a["t"][-1], o["t"][-1])+1e-9, .01)
    for t in T:
        for x, d, n, c in zip(ax, (a, o), ("Aphros: soap keeps the bubbles apart", "OpenFOAM: bubbles merge and leave"), (MAIN, ACC)):
            i = int(np.argmin(np.abs(d["t"]-t))); x.clear(); x.imshow(d["a"][i]/255., origin="lower", extent=(0, 30, 0, 32), cmap=WATER, vmin=0, vmax=1, interpolation="bilinear"); (f"s{i}" in d) and x.add_collection(LineCollection([q for q in d[f"s{i}"]*1e3 if abs(q[0, 0]-q[1, 0]) < 5], colors=INK, lw=1.3)); x.set_xlim(0, 30); x.set_ylim(0, 32); x.set_xticks([]); x.set_yticks([]); x.set_title(n, fontsize=11, color=c); x.text(.5, 30.2, f"{d['n'][i]} bubble{'s' if d['n'][i] != 1 else ''}", fontsize=12, color=INK); [q.set_visible(False) for q in x.spines.values()]
        fig.suptitle(f"50 bubbles of 2 mm rise in soapy water          {t:.2f} s", x=.01, ha="left", fontsize=12); film.add(fig, 2)
    film.add(fig, 25); film.close(fig)


def foamfield(p): q = open(p).read(); return np.array(re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", q, re.S)[1].replace("(", "").replace(")", "").split(), float)


def step_driver1985():
    from scipy.interpolate import LinearNDInterpolator as Li
    w = f"{W}step_driver1985/openfoam/"; J_ = J(w+"step.json"); d = "kOmegaSSTfine" if "kOmegaSSTfine" in J_ else "kOmegaSST"; T = max((a for a in os.listdir(w+d) if a.isdigit()), key=int); h = .0127; X = np.c_[foamfield(f"{w}{d}/{T}/Cx"), foamfield(f"{w}{d}/{T}/Cy")]/h; U = foamfield(f"{w}{d}/{T}/U").reshape(-1, 3)[:, :2]/44.2; k = (X[:, 0] > -3) & (X[:, 0] < 13); X, U = X[k], U[k]; gx, gy = np.linspace(-2, 12, 900), np.linspace(0, 3.2, 240); A, B = np.meshgrid(gx, gy); V = Li(X, U)(A, B); out = (A < 0) & (B < 1); V[out] = np.nan
    fig, (x, y) = plt.subplots(2, 1, figsize=(9.4, 5.4), constrained_layout=True, gridspec_kw=dict(height_ratios=[1.25, 1]), sharex=True); im = x.pcolormesh(gx, gy, V[:, :, 0], cmap=BOTH, vmin=-1, vmax=1, shading="gouraud"); x.streamplot(gx, gy, V[:, :, 0], V[:, :, 1], color=INK, linewidth=.6, density=(1.7, .9), arrowsize=.6); x.fill_between([-2, 0], 0, 1, color="#C9D3D6"); x.set_xlim(-2, 12); x.set_ylim(0, 3.2); x.set_ylabel("Height / step"); x.plot([6.26, 6.26], [0, .45], color="#E9571F", lw=3); x.text(6.35, .32, "measured reattachment", color="#B8370D", fontsize=10); fig.colorbar(im, ax=x, label="Speed / inflow"); x.set_title("Turbulent air flow over a step, OpenFOAM (k-omega SST)")
    M = np.loadtxt(R+"/benchmarks/step_driver1985/data/cf.exp.dat", skiprows=3); y.axhline(0, color="#C9D3D6", lw=1); y.axvspan(6.16, 6.36, color="#FFD9C4", lw=0)
    for m, c, n in ((d, MAIN, "k-omega SST"), ("SpalartAllmaras", "#7B5EA7", "Spalart-Allmaras")): y.plot(J_[m]["x"], 1e3*np.array(J_[m]["friction"]), color=c, lw=2, label=n)
    y.errorbar(M[:, 0], 1e3*M[:, 1], 1e3*M[:, 2], fmt="o", mfc="white", mec=INK, ecolor=INK, ms=5, lw=1, label="Measured, Driver and Seegmiller 1985"); y.set_ylim(-2.8, 3.8); y.set_xlabel("Distance / step"); y.set_ylabel("Friction x 1000"); y.legend(loc="upper right", ncol=3, fontsize=9); y.set_title("Friction on the floor: zero where the flow attaches again"); picture("step_driver1985", "step", fig)


def channel_moser1999():
    c = J(f"{W}channel_moser1999/openfoam/channel.json"); D = R+"/benchmarks/channel_moser1999/data/"; M, Q = np.loadtxt(D+"chan395.means"), np.loadtxt(D+"chan395.reystress"); N = dict(SpalartAllmaras=("Spalart-Allmaras", "#7B5EA7"), kOmegaSST=("k-omega SST", MAIN), LaunderSharmaKE=("Launder-Sharma k-epsilon", "#8A9BA1"), les_WALE=("LES, coarse grid", ACC)); fig, (x, y) = plt.subplots(1, 2, figsize=(9.6, 4.1), constrained_layout=True); x.plot(M[1:, 1], M[1:, 2], "o", mfc="white", mec=INK, ms=5, markevery=6, label="DNS (every eddy resolved)"); y.plot(Q[1:, 1], Q[1:, 2:5].sum(1)/2, "o", mfc="white", mec=INK, ms=5, markevery=6)
    for k, (n, col) in N.items():
        if k in c: x.plot(np.array(c[k]["y"])*392.24, c[k]["u"], color=col, lw=2, label=n); c[k]["k"] and y.plot(np.array(c[k]["y"])*392.24, c[k]["k"], color=col, lw=2)
    x.set_xscale("log"); x.set_xlim(.4, 400); x.set_ylim(0, 22); x.set_xlabel("Distance from the wall (wall units)"); x.set_ylabel("Mean speed / friction velocity"); x.legend(fontsize=9); x.set_title("Mean speed"); y.set_xscale("log"); y.set_xlim(.4, 400); y.set_ylim(0, 6.8); y.set_xlabel("Distance from the wall (wall units)"); y.set_ylabel("Energy of the fluctuations"); y.set_title("Fluctuations near the wall"); picture("channel_moser1999", "profiles", fig)


def creep_tube():
    sys.path.insert(0, R+"/benchmarks/creep_tube"); import creep_exact as ex
    d = J(f"{W}creep_tube/fenicsx/creep_20.json"); c = J(f"{W}creep_tube/code_aster/creep_20.json"); fig, (x, y) = plt.subplots(1, 2, figsize=(9.2, 4.5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.25])); film = Film("creep_tube", "creep"); r, t = np.array(d["r"]), np.array(d["t"]); g = np.linspace(1, 2, 200); th = np.linspace(0, 2*np.pi, 181); rr = np.linspace(1, 2, 60); X, Y = rr[:, None]*np.cos(th), rr[:, None]*np.sin(th); T = np.r_[0, np.geomspace(1e-3, 1, 89)]*t[-1]; H = np.array(d["hoop"])
    for j, q in enumerate(T):
        h = np.array([np.interp(q, t, H[:, k]) for k in range(len(r))]); x.clear(); y.clear(); im = x.pcolormesh(X, Y, np.interp(rr, r, h)[:, None]*np.ones(len(th)), cmap=HEAT, vmin=60, vmax=170, shading="gouraud"); x.set_aspect("equal"); x.set_axis_off(); x.text(0, 0, "pressure", ha="center", va="center", color=MUTED); x.set_title("Hoop stress in the wall")
        y.plot(g, ex.lame_t(g), color="#B9C2C6", lw=5, alpha=.7, label="Exact at the start (elastic)"); y.plot(g, ex.st(g), color=ACC, lw=6, alpha=.45, label="Exact after a long time"); y.plot(r, h, color=MAIN, lw=2.2, label="FEniCSx"); k = min(range(len(c["t"])), key=lambda k: abs(np.log((c["t"][k]+1e-9)/(q+1e-9)))); y.plot(c["r"], c["hoop"][k], "o", mfc="white", mec=INK, ms=4, label="code_aster"); y.set_xlim(1, 2); y.set_ylim(55, 185); y.set_xlabel("Radius"); y.set_ylabel("Hoop stress [MPa]"); y.legend(loc="upper center", ncol=2, fontsize=8.5); y.set_title(f"A tube under pressure creeps          {q:5.1f} h")
        if j == 0: fig.colorbar(im, ax=x, shrink=.7, label="MPa")
        film.add(fig, 2)
    film.add(fig, 25); film.close(fig)


def contact_hertz():
    sys.path.insert(0, R+"/benchmarks/contact_hertz"); import hertz_exact as ex
    D = [(n, c, k, J(f"{W}contact_hertz/{f}.json")) for n, c, k, f in (("GetFEM", MAIN, "o", "getfem/hertz_h2"), ("code_aster", "#7B5EA7", "s", "code_aster/hertz_h2" if os.path.exists(W+"contact_hertz/code_aster/hertz_h2.json") else "code_aster/hertz_h1"))]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3), constrained_layout=True, sharey=True); g = np.linspace(-1.3, 1.3, 2601)
    for x, k in zip(ax, ("hertz", "mindlin")):
        d = D[0][3]; P = d[k+"_load"]; Q = d[k+"_force_ratio"]*ex.MU*P; a = ex.half_width(P); p0 = 2*P/np.pi/a; x.plot(g, ex.pressure(g*a, P)/p0, color=ACC, lw=6, alpha=.45, label="Exact pressure"); k == "mindlin" and x.plot(g, ex.shear(g*a, P, Q)/p0/ex.MU, color="#C93F12", lw=6, alpha=.3, label="Exact friction / 0.3")
        for n, c, m, e in D:
            P = e[k+"_load"]; a = ex.half_width(P); p0 = 2*P/np.pi/a; q = np.array(e[k+"_x"])/a; x.plot(q, np.array(e[k+"_p"])/p0, m, mfc="white", mec=c, ms=4.5, label=n)
            if k == "mindlin": x.plot(q, np.abs(e[k+"_q"])/p0/ex.MU, m, color=c, ms=3.2)
        x.set_xlim(-1.3, 1.3); x.set_ylim(0, 1.35); x.set_xlabel("Position / half width of the contact"); x.legend(fontsize=8.5, loc="upper right", ncol=2)
    ax[0].set_ylabel("Stress / highest pressure"); ax[0].set_title("Pressed: Hertz"); ax[1].set_title("Then pushed sideways: middle sticks, edges slip"); picture("contact_hertz", "hertz", fig)


def blast_sedov():
    sys.path.insert(0, R+"/benchmarks/blast_sedov"); from sedov import Blast
    from matplotlib.collections import PolyCollection
    d = np.load(f"{W}blast_sedov/mfem/fields_blast.npz"); q = int(d["q"]); N = sum(k.startswith("t") for k in d.files); o = np.argsort([float(d[f"t{j}"]) for j in range(N)]); B = Blast(2); fig, (x, y) = plt.subplots(1, 2, figsize=(9.6, 4.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1])); film = Film("blast_sedov", "blast"); CM = LSC.from_list("blast", ["#0A3A47", "#0B6E7F", "#EAF3F4", "#FFC896", "#FF7A3D", "#C93F12"]); from matplotlib.colors import TwoSlopeNorm; nm = TwoSlopeNorm(1., 0., 5.5); I = np.array([[i+k*(q), i+1+k*q, i+1+(k+1)*q, i+(k+1)*q] for k in range(q-1) for i in range(q-1)])
    for n, j in enumerate(o):
        t = float(d[f"t{j}"]); P, V = d[f"x{j}"].reshape(-1, q*q, 2), d[f"v{j}"].reshape(-1, q*q); C = P[:, I].reshape(-1, 4, 2); v = V[:, I].mean(2).ravel(); x.clear(); y.clear(); im = PolyCollection(np.concatenate([C*[a, b] for a in (1, -1) for b in (1, -1)]), array=np.tile(v, 4), cmap=CM, norm=nm, edgecolors="face", lw=.2); x.add_collection(im); Rs = B.radius(max(t, 1e-6)); x.add_patch(plt.Circle((0, 0), Rs, fc="none", ec=INK, lw=1.3, ls="--")); x.set_xlim(-1, 1); x.set_ylim(-1, 1); x.set_aspect("equal"); x.set_axis_off(); x.set_title("Density (dashed: exact shock front)")
        g = np.r_[np.linspace(1e-3, Rs*.999999, 600), Rs*1.000001, 1.05]; y.plot(g, B(g, max(t, 1e-6))[1], color=ACC, lw=5, alpha=.5, label="Exact"); r = np.hypot(*P.reshape(-1, 2).T); y.plot(r, V.ravel(), ".", color=MAIN, ms=1.6, alpha=.35, label="Laghos, all points"); y.set_xlim(0, 1.02); y.set_ylim(0, 6.6); y.set_xlabel("Distance from the explosion"); y.set_ylabel("Density / density of the gas at rest"); y.legend(loc="upper left", markerscale=6); y.set_title(f"Blast wave          time {t:.2f}")
        if n == 0: fig.colorbar(im, ax=x, shrink=.7)
        film.add(fig, 3)
    o = W+"blast_sedov/openfoam/blast.json"
    if os.path.exists(o): q_ = J(o)["256"]; y.plot(q_["r"], [np.nan if v is None else v for v in q_["density"]], color="#7B5EA7", lw=2, label="OpenFOAM, 65k cells"); y.legend(loc="upper left", markerscale=6)
    film.add(fig, 35); fig.savefig(film.f+".png", dpi=150); film.close()


def rubber_rivlin():
    sys.path.insert(0, R+"/benchmarks/rubber_rivlin"); import rubber as ex
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    w = f"{W}rubber_rivlin/"; D = {k: np.load(f"{w}fenicsx/fields_n4_{k}.npz") for k in ("shell", "cyl")}; J_ = J(w+"fenicsx/rivlin_n4.json"); Jg = J(w+"getfem/rivlin_n4.json") if os.path.exists(w+"getfem/rivlin_n4.json") else None; Jc = {k: J(f"{w}code_aster/rivlin_n4_{k}_3D_SI.json") for k in ("shell", "cyl")}; Q = {}
    for k, d in D.items():                                  # outer faces of the cells (corners of the dolfinx numbering), split into 4 with the middle nodes would be finer; corners are enough here
        c = d["cells"]; F = np.vstack([c[:, f] for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))]); K = np.sort(F, 1); _, i, n = np.unique(K, axis=0, return_index=True, return_counts=True); Q[k] = F[i[n == 1]]
    fig = plt.figure(figsize=(10, 7.4)); film = Film("rubber_rivlin", "rubber"); S = {k: np.r_[1. if k == "shell" else 0., d["steps"]] for k, d in D.items()}; U = {k: np.concatenate([0*d["u"][:1], d["u"]]) for k, d in D.items()}; norm = plt.Normalize
    for j, q in enumerate(np.linspace(0, 10, 91)):
        i = min(int(q), 9); a = q-i; fig.clear(); A = [fig.add_axes(b, projection="3d") for b in ([-.02, .43, .46, .5], [-.02, -.02, .46, .5])]; B = [fig.add_axes(b) for b in ([.54, .56, .43, .34], [.54, .08, .43, .34])]
        for x, k in zip(A, ("shell", "cyl")):
            d, X = D[k], D[k]["X"]; Y = X+(1-a)*U[k][i]+a*U[k][i+1]; f = Q[k]; r0 = np.linalg.norm(X, axis=1) if k == "shell" else np.hypot(X[:, 0], X[:, 1]); v = np.linalg.norm(Y, axis=1)/r0 if k == "shell" else X[:, 2]; P = Y[f]; C = v[f].mean(1); x.add_collection3d(Poly3DCollection(P, facecolors=HEAT(norm(1, 3)(C)) if k == "shell" else np.where((((np.arctan2(X[f, 1], X[f, 0]).mean(1)+np.pi)/(np.pi/4)).astype(int) % 2 == 0)[:, None], plt.matplotlib.colors.to_rgba(ACC), plt.matplotlib.colors.to_rgba("#FFD2BC")), edgecolors="#0C273066", lw=.4)); L = 3.05 if k == "shell" else 1.05; x.set_xlim(0 if k == "shell" else -L, L); x.set_ylim(0 if k == "shell" else -L, L); x.set_zlim(0, L if k == "shell" else 1); x.set_box_aspect((1, 1, 1) if k == "shell" else (2.1, 2.1, 1)); x.set_axis_off(); x.view_init(22, 222 if k == "shell" else 40)
        s1, s2 = (np.interp(q, range(11), S[k]) for k in ("shell", "cyl")); g = np.linspace(1.0005, 3, 80); B[0].plot(g, [ex.shell_pressure(z) for z in g] if j == 0 else rubber_rivlin.g, color=ACC, lw=6, alpha=.45, label="Exact")
        if j == 0: rubber_rivlin.g = [ex.shell_pressure(z) for z in g]
        t = np.linspace(0, 2, 60); B[1].plot(t, ex.torque(t), color=ACC, lw=6, alpha=.45, label="Exact torque"); B[1].plot(t, -ex.end_force(t), color="#7B5EA7", lw=6, alpha=.3, label="Exact force on the ends")
        T = [("FEniCSx", MAIN, "o", 8, J_["shell_Q2Q1"], J_["cyl_Q2Q1"])]+([("GetFEM", INK, "x", 6, Jg["shell_Q2P1"], Jg["cyl_Q2P1"])] if Jg else [])+[("code_aster", "#C93F12", "+", 9, Jc["shell"], Jc["cyl"])]
        for n, c, m, z, h, y in T:
            k = np.array(h["steps"]) <= s1+1e-9; B[0].plot(np.array(h["steps"])[k], np.array(h["pressure"])[k], m, color=c, mfc="none", ms=z, mew=1.6, label=n); k = np.array(y["steps"]) <= s2+1e-9; B[1].plot(np.array(y["steps"])[k], np.array(y["torque"])[k], m, color=c, mfc="none", ms=z, mew=1.6); B[1].plot(np.array(y["steps"])[k], -np.array(y["force"])[k], m, color=c, mfc="none", ms=z, mew=1.6)
        L1 = J(w+"fenicsx/rivlin_n2.json"); B[0].plot(np.r_[1, L1["shell_Q1"]["steps"]], np.r_[0, L1["shell_Q1"]["pressure"]], color="#8A9BA1", lw=1.6, ls="--", label="Linear cells: wrong"); B[1].plot(np.r_[0, L1["cyl_Q1"]["steps"]], np.r_[0, L1["cyl_Q1"]["torque"]], color="#8A9BA1", lw=1.6, ls="--", label="Linear cells: wrong torque")
        B[0].set_xlim(1, 3.05); B[0].set_ylim(0, 1.4); B[0].set_xlabel("Inner radius / inner radius at rest"); B[0].set_title("Pressure inside"); B[0].legend(fontsize=9, loc="lower right"); B[1].set_xlim(0, 2.05); B[1].set_ylim(0, 4.4); B[1].set_xlabel("Twist [rad]"); B[1].set_title("Torque, and force that keeps the length"); B[1].legend(fontsize=9, loc="upper left"); fig.text(.02, .955, "Rubber in 3D: a hollow sphere blown up (one eighth, seen from inside), a cylinder twisted", fontsize=12.5); film.add(fig, 2)
    film.add(fig, 25); film.close(fig)


def porous_mandel():
    sys.path.insert(0, R+"/benchmarks/porous_mandel"); import mandel as ex
    D = [(n, c, m, z, J(f"{W}porous_mandel/{t}/mandel_16.json")) for n, c, m, z, t in (("FEniCSx", MAIN, "o", 8, "fenicsx"), ("GetFEM", INK, "x", 6, "getfem"), ("code_aster", "#C93F12", "+", 9, "code_aster"))]; fig, ax = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1])); film = Film("porous_mandel", "mandel"); g = np.linspace(0, 1, 200); T = np.geomspace(1e-3, 1, 110); tt = np.geomspace(1e-3, 1, 200); E_ = [float(ex.pressure(0., q)) for q in tt]
    for q in T:
        for x in ax: x.clear()
        h = 1+.35*(ex.plate(q)); X, Y = np.meshgrid(np.r_[-g[::-1], g], [0, 1]); p = np.r_[ex.pressure(g, q)[::-1], ex.pressure(g, q)]; im = ax[0].pcolormesh(X, np.array([[-h], [h]])*np.ones(X.shape), np.vstack([p, p]), cmap=WATER, vmin=0, vmax=.6, shading="gouraud"); [ax[0].add_patch(plt.Rectangle((-1.15, s*h-(0 if s > 0 else .12)), 2.3, .12, color="#4A5F66")) for s in (1, -1)]; [ax[0].annotate("", (0, s*(h+.12)), (0, s*(h+.42)), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.4)) for s in (1, -1)]; f = float(-(ex.pressure(1., q)-ex.pressure(.99, q))/.01); [ax[0].annotate("", (s*(1.05+.12*min(f, 3)), y), (s*1.03, y), arrowprops=dict(arrowstyle="-|>", color=MAIN, lw=1.8)) for s in (1, -1) for y in (-.5, 0, .5)]; ax[0].set_xlim(-1.5, 1.5); ax[0].set_ylim(-1.45, 1.45); ax[0].set_aspect("equal"); ax[0].set_axis_off(); ax[0].set_title("Squeezed wet block, pressure of the liquid", fontsize=11)
        ax[1].plot(g, ex.pressure(g, q), color=ACC, lw=6, alpha=.45, label="Exact"); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, .62); ax[1].set_xlabel("Distance from the middle"); ax[1].set_title("Pressure from the middle to the side", fontsize=11); s = max((float(k) for k in D[0][4]["profiles"] if float(k) <= q*1.0001), default=None)
        if s and q/s < 1.25: [ax[1].plot(*[np.array(v)[::2] for v in d["profiles"][f"{s:g}"]], m, color=c, mfc="none", ms=z, mew=1.5) for n, c, m, z, d in D]
        ax[2].plot(tt, E_, color=ACC, lw=6, alpha=.45, label="Exact"); ax[2].set_xscale("log"); ax[2].set_xlim(1e-3, 1); ax[2].set_ylim(0, .62); ax[2].set_xlabel("Time"); ax[2].set_title("In the middle: first up, then down", fontsize=11)
        for n, c, m, z, d in D: t, v = np.array(d["t"]), np.array(d["mid"]); k = np.where((t <= q) & (t > 1e-3))[0][::24]; ax[2].plot(t[k], v[k], m, color=c, mfc="none", ms=z, mew=1.5, label=n)
        ax[2].legend(fontsize=9, loc="lower left"); film.add(fig, 2)
        if .095 < q < .101: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 25); film.close()


def channel_dns():                                          # video of our direct simulation
    d = f"{W}channel_moser1999/openfoam/dns/postProcessing/slices"; T = [t for t in sorted(os.listdir(d), key=float) if float(t) > 6][::2]; rd = lambda t, n: np.array(open(f"{d}/{t}/U_{n}.raw").read().split("U_z\n", 1)[1].split(), float).reshape(-1, 6); A, B = rd(T[0], "side"), rd(T[0], "floor"); o1, o2 = np.lexsort((A[:, 0].round(5), A[:, 1].round(5))), np.lexsort((B[:, 0].round(5), B[:, 2].round(5))); nx = len(np.unique(A[:, 0].round(5))); y = A[o1, 1].reshape(-1, nx)[:, 0]; g = np.linspace(0, 2, 160)
    def side(t): S = rd(t, "side")[o1, 3].reshape(-1, nx); S = np.vstack([0*S[:1], S, 0*S[:1]]); q = np.r_[0, y, 2]; k = np.clip(np.searchsorted(q, g)-1, 0, len(q)-2); a = ((g-q[k])/(q[k+1]-q[k]))[:, None]; return S[k]*(1-a)+S[k+1]*a
    top = lambda t: rd(t, "floor")[o2, 3].reshape(-1, nx); fig, ax = plt.subplots(2, 1, figsize=(8.6, 8.4), constrained_layout=True); film = Film("channel_moser1999", "dns", fps=12); kw = dict(origin="lower", extent=(0, 4, 0, 2), interpolation="bicubic"); im = [ax[0].imshow(side(T[0]), cmap=FLOW, vmin=0, vmax=20, **kw), ax[1].imshow(top(T[0]), cmap=BOTH, vmin=2, vmax=17, **kw)]; [(x.set_xticks([]), x.set_yticks([]), fig.colorbar(i, ax=x, label="Speed / friction velocity", shrink=.8)) for i, x in zip(im, ax)]; ax[1].set_title("Seen from above, close to the wall: fast and slow streaks", fontsize=11)
    fig.canvas.draw(); fig.set_layout_engine("none")
    for t in T: im[0].set_data(side(t)); im[1].set_data(top(t)); ax[0].set_title(f"Turbulent flow between two plates, without a turbulence model, from the side          time {float(t)-6:.2f}", fontsize=11); film.add(fig)
    film.close(fig, width=440, fps=8)


def bree_ratchet():
    sys.path.insert(0, R+"/benchmarks/bree_ratchet"); import bree as ex
    w = f"{W}bree_ratchet/"; f, c, F = J(w+"fenicsx/bree_20.json")["cases"], J(w+"code_aster/bree_20.json")["cases"], np.load(w+"fenicsx/fields_bree_20.npz"); fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.3), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, .9, 1.25])); film = Film("bree_ratchet", "ratchet", fps=16); X, Y = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 4.5, 226)); G = np.array([[ex.growth(a, b) if a < 1 else 2*b for a, b in zip(p, q)] for p, q in zip(X, Y)]); cut = [None]
    C = dict(settles="#7B5EA7", cycles=MAIN, grows=ACC, grows_fast=INK); im = ax[0].imshow(np.ma.masked_less_equal(G, 0), origin="lower", extent=(0, 1, 0, 4.5), aspect="auto", cmap=HEAT, vmin=0, vmax=6, alpha=.75); ax[0].set_facecolor("#EEF3F4"); fig.colorbar(im, ax=ax[0], label="Growth per cycle (exact)", extend="max"); [ax[0].plot(p["X"], p["Y"], "o", color=C[k], ms=10, mec="white", mew=1.6) for k, p in f.items()]; ax[0].text(.06, .7, "settles"); ax[0].text(.03, 3.6, "yields to\nand fro"); ax[0].text(.62, 3.6, "grows"); ax[0].set_xlabel("Steady pull / yield stress"); ax[0].set_ylabel("Heat (thermal stress / yield stress)"); ax[0].set_title("What the wall does", fontsize=11.5)
    H = {k: np.array(p["history"]) for k, p in f.items()}; Hc = {k: np.array(p["history"]) for k, p in c.items()}; n = len(H["grows"]); t = np.r_[np.arange(1, 5)/4, 1+np.arange(1, n-3)/10]; x = F["x"]; k_ = "grows_fast"; th = 2*f[k_]["Y"]*x
    for j in range(0, n, 2):
        ax[1].clear(); ax[2].clear(); s = F[k_][j]; hot = H[k_][j, 1]; ax[1].fill_between(x, 0, s, color=INK, alpha=.18, lw=0); ax[1].plot(x, s, color=INK, lw=2.2, label="Stress / yield stress"); ax[1].plot(x, hot*x*2, color="#C93F12", lw=2, ls="--", label="Temperature"); [ax[1].axhline(v, color=MUTED, lw=.8, ls=":") for v in (1, -1)]; ax[1].set_xlim(-.5, .5); ax[1].set_ylim(-1.3, 1.75); ax[1].set_xticks([-.5, .5], ["outside", "inside"]); ax[1].legend(fontsize=9, loc="upper left", ncols=1); ax[1].set_title("Across the wall (pull 0.5, heat 3)", fontsize=11.5)
        for k in H: q = np.array(H[k]); ax[2].plot(t[:j+1], q[:j+1, 2], color=C[k], lw=2); q = Hc[k]; m = (q[:, 3] <= t[j]+1e-9) & (np.abs(q[:, 3]-np.round(q[:, 3])) < 1e-6); ax[2].plot(q[m, 3], q[m, 2], "+", color=C[k], ms=10, mew=1.8); a = H[k]; e = np.arange(2, 10); base = a[3+20*8, 2]; ax[2].plot(1+2*(e-1), base+f[k]["exact"]*(e-9), "o", color=C[k], alpha=.3, ms=11, mew=0)
        ax[2].plot([], [], color=MUTED, lw=2, label="FEniCSx"); ax[2].plot([], [], "+", color=MUTED, ms=10, mew=1.8, label="code_aster"); ax[2].plot([], [], "o", color=MUTED, alpha=.35, ms=11, mew=0, label="Exact growth per cycle"); ax[2].legend(fontsize=9, loc="upper left"); ax[2].set_xlim(0, 17.4); (j == 112 and fig.savefig(film.f+".png", dpi=150)); ax[2].set_ylim(-.2, 18); ax[2].set_xticks(1+2*np.arange(0, 9, 2), np.arange(0, 9, 2)); ax[2].set_xlabel("Heating cycles"); ax[2].set_title("Length gained / length gained at first yield", fontsize=11.5); film.add(fig)
    film.add(fig, 22); film.close(fig)


def paste_pipe():
    sys.path.insert(0, R+"/benchmarks/paste_pipe"); import paste as ex
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}paste_pipe/"; f, o = J(w+"fenicsx/paste_12.json"), J(w+"openfoam/paste_foam.json"); V = np.load(w+"fenicsx/fields_video.npz"); P = np.load(w+"fenicsx/fields_pipe.npz"); O = np.load(w+"openfoam/fields_foam.npz"); X = V["X"]; tri = Tr(X[:, 0], X[:, 1]); g = np.linspace(1e-4, 1-1e-4, 120); GX, GY = np.meshgrid(g, g); fig, ax = plt.subplots(1, 3, figsize=(12, 4.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.12, .9, 1.1])); film = Film("paste_pipe", "paste", fps=10); C = dict(sauce=ACC, paste=MAIN, gel="#7B5EA7"); top0 = V["u"][0].max(); ti, cb = V["ty"], None
    for name, (ty, n) in ex.FLUIDS.items():
        r = np.linspace(-1, 1, 300); ax[1].plot(ex.speed(np.abs(r), ty, n), r, color=C[name], lw=6, alpha=.35); q = np.where(np.abs(P["X"][:, 1]) < 1e-9)[0]; q = q[np.argsort(P["X"][q, 0])][::4]; ax[1].plot(P[name][q], P["X"][q, 0], "o", color=C[name], mfc="none", ms=6, mew=1.4); x, y, u = O[name]; k = np.where(y < y.min()*1.5)[0]; k = k[np.argsort(x[k])][::5]; ax[1].plot(u[k], -x[k], "x", color=C[name], ms=6, mew=1.5); ax[1].text(ex.speed(0., ty, n)+(-.008 if name == "paste" else .008), .12, name, color=C[name], va="center", ha="right" if name == "paste" else "left", fontsize=11)
    ax[1].plot([], [], color=MUTED, lw=6, alpha=.35, label="Exact"); ax[1].plot([], [], "o", color=MUTED, mfc="none", label="FEniCSx"); ax[1].plot([], [], "x", color=MUTED, label="OpenFOAM"); ax[1].legend(fontsize=9, loc="upper right"); ax[1].set_xlim(0, .4); ax[1].set_ylim(-1.03, 1.03); ax[1].set_yticks([-1, 0, 1], ["wall", "axis", "wall"]); ax[1].set_xlabel("Speed"); ax[1].set_title("Three liquids in a pipe", fontsize=11.5)
    b = [d for d in o["duct"]]; F = lambda n: np.array(sorted((d["yield_stress"], d["flow"]) for d in b if d["nu0"] == n)).T; z = np.array([(d["yield_stress"], d["flow"]) for d in f["duct"]]).T
    for j, t in enumerate(ti):
        a = ax[0]; a.clear(); u = LI(tri, V["u"][j])(GX, GY).filled(0); gr = np.hypot(*np.gradient(u, g, g)); m = u.max(); go = m > 2e-5; full = np.block([[u[::-1, ::-1], u[::-1]], [u[:, ::-1], u]]); solid = gr < 2e-3*max(m, 1e-3)*4; solid = np.block([[solid[::-1, ::-1], solid[::-1]], [solid[:, ::-1], solid]]); im = a.imshow(full/top0, origin="lower", extent=(-1, 1, -1, 1), cmap=FLOW, vmin=0, vmax=max(m/top0, .004) if go else 1, interpolation="bilinear"); a.contour(np.linspace(-1, 1, 240), np.linspace(-1, 1, 240), solid.astype(float), [.5], colors=ACC, linewidths=1.4) if go and t > 0 else None; a.set_xticks([]); a.set_yticks([]); a.set_title(f"Square duct, yield stress {t:.2f}\n"+(f"fastest: {100*m/top0:.2g} % of the thin liquid" if go else "everything stands still"), fontsize=11.5); a.text(0, -1.13, "orange: edge of the paste that moves or stands as a solid", ha="center", fontsize=8.5, color=MUTED)
        a = ax[2]; a.clear(); a.axvline(ex.STOP, color=ACC, lw=6, alpha=.4, label="Exact: stops here"); a.semilogy(*z, "o-", color=MAIN, mfc="none", ms=7, mew=1.5, lw=1.4, label="FEniCSx"); a.semilogy([z[0][-1], f["stops"]], [z[1][-1], 1e-6], color=MAIN, lw=1.4); a.semilogy(*F(1e4), "x--", color=INK, ms=7, mew=1.6, lw=1, label="OpenFOAM, solid 10 000 times thicker"); a.semilogy(*F(1e2), "+--", color="#C93F12", ms=9, mew=1.6, lw=1, label="OpenFOAM, solid 100 times thicker"); a.axvline(t, color=MUTED, lw=1, ls=":"); a.set_xlim(0, .62); a.set_ylim(1e-6, 2); a.legend(fontsize=8.5, loc="lower left"); a.set_xlabel("Yield stress"); a.set_ylabel("Flow through the duct"); a.set_title("The paste must stop. Does it?", fontsize=11.5); film.add(fig, 3)
        if abs(t-.3) < 1e-6: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 15); film.close()


def crack_injected():
    import csv; B_ = R+"/benchmarks/crack_injected/data/"; rd = lambda f: [{k: float(v) for k, v in r.items()} for r in csv.DictReader(l for l in open(B_+f) if l[0] != "#")]; w = f"{W}crack_injected/"; f, g = (J(f"{w}{t}/injected.json") for t in ("fenicsx", "getfem")); F = np.load(w+"fenicsx/fields_inject.npz"); M = np.array([(r["t_s"], r["R_mm"]) for r in rd("radius.csv") if r["experiment"] == 3]); P = rd("profiles.csv"); x, t, Rt, Wt = F["x"], F["t"], F["R"]*1e3, F["w"]*1e3; naive = f["experiments"][2]; fr = np.unique(np.r_[np.linspace(.3, 45, 70), np.geomspace(45, 760, 35)]); fig = plt.figure(figsize=(12, 5.6)); film = Film("crack_injected", "gelatin", fps=12); V = np.interp(fr, f["real_volume"]["volume_t"], np.array(f["real_volume"]["volume"])*1e6)
    for q in fr:
        fig.clear(); a = fig.add_axes([-.03, .04, .52, .84], projection="3d"); i = min(np.searchsorted(t, q), len(t)-1); rr = x*Rt[i]; hh = Wt[i]/2; th = np.linspace(0, 2*np.pi, 73); RR, TT = np.meshgrid(rr, th); top = np.tile(hh, (len(th), 1)); c = FLOW(np.clip(2*top/2.2, 0, 1)*.85+.1); [a.plot_surface(RR*np.cos(TT), RR*np.sin(TT), s*top*3, facecolors=c, rstride=1, cstride=1, lw=0, antialiased=False, shade=True) for s in (-1, 1)]; b = 31; [a.plot(*np.array(e).T, color="#D9B26A", lw=1.2, alpha=.9) for e in [((-b, -b, z), (b, -b, z)) for z in (-14, 14)]+[((b, -b, z), (b, b, z)) for z in (-14, 14)]+[((b, b, z), (-b, b, z)) for z in (-14, 14)]+[((-b, b, z), (-b, -b, z)) for z in (-14, 14)]+[((u, v, -14), (u, v, 14)) for u in (-b, b) for v in (-b, b)]]; a.plot([0, 0], [0, 0], [hh[0]*3, 24], color="#4A5F66", lw=3.4); a.set_xlim(-b, b); a.set_ylim(-b, b); a.set_zlim(-14, 22); a.set_box_aspect((62, 62, 36), zoom=1.02); a.set_axis_off(); a.view_init(20, -58)
        fig.text(.03, .93, "Oil pumped into gelatin opens a crack", fontsize=14); fig.text(.03, .875, f"{q:.0f} s"+("   pump running" if q < 36 else "   pump stopped"), fontsize=12, color="#C93F12" if q < 36 else MUTED); fig.text(.03, .03, "Computed with the oil volume measured in the crack. Thickness drawn 3 times larger.", fontsize=9, color=MUTED)
        y = fig.add_axes([.52, .57, .46, .35]); y.semilogx(naive["t"], np.array(naive["R"])*1e3, color="#C93F12", ls="--", lw=1.6, label="Computed, all injected oil in the crack"); y.semilogx(t[:i+1], Rt[:i+1], color=MAIN, lw=2.4, label="Computed, measured volume (FEniCSx)"); G = np.array(g["real_volume"]["t"]); y.semilogx(G[G <= q][::6], np.array(g["real_volume"]["R"])[G <= q][::6]*1e3, "x", color=INK, ms=6, mew=1.4, label="GetFEM"); k = M[:, 0] <= q; y.semilogx(*M[k].T, "o", color=ACC, mfc="none", ms=7, mew=1.6, label="Measured (Tanikella et al.)"); y.set_xlim(.3, 1000); y.set_ylim(0, 45); y.set_ylabel("Radius [mm]"); y.set_xlabel("Time [s]", labelpad=0); y.legend(fontsize=8.5, loc="upper left"); y.set_title("Radius of the crack", fontsize=11.5)
        z = fig.add_axes([.52, .1, .46, .3]); s = np.r_[-rr[::-1], rr]; z.fill_between(s, -np.r_[hh[::-1], hh], np.r_[hh[::-1], hh], color=MAIN, alpha=.85, lw=0); p = max((u for u in P if u["t_s"] <= q*1.02), key=lambda u: u["t_s"], default=None); z.set_xlim(-32, 32); z.set_ylim(-1.5, 1.5); z.set_xlabel("Distance from the needle [mm]"); z.set_ylabel("Thickness [mm]"); z.set_title("Cut through the crack"+(f" (orange: measured at {p['t_s']:.0f} s)" if p else ""), fontsize=11.5)
        if p: z.plot([-p["R_mm"], p["R_mm"]], [0, 0], "|", color=ACC, ms=26, mew=2.4); z.plot([0, 0], [-p["thickest_mm"]/2, p["thickest_mm"]/2], "_", color=ACC, ms=26, mew=2.4)
        film.add(fig)
    film.add(fig, 18); film.close(fig)


def sound_cylinder():
    sys.path.insert(0, R+"/benchmarks/sound_cylinder")
    from scipy.interpolate import LinearNDInterpolator as LN
    from scipy.special import h1vp, hankel1, jvp
    d, g = (np.load(f"{W}sound_cylinder/{t}/fields_sound.npz") for t in ("fenicsx", "getfem")); k = float(d["k"]); q = np.linspace(-2.1, 2.1, 420); X, Y = np.meshgrid(q, q); r = np.hypot(X, Y); f = LN(np.c_[d["x"], d["y"]], d["u"])(X, np.abs(Y)+1e-9); T = np.where(r > 1, f+np.exp(1j*k*X), np.nan); th = np.linspace(0, np.pi, 361); ex = np.exp(1j*k*np.cos(th))
    for n in range(int(k)+40): ex = ex-(1 if n == 0 else 2)*1j**n*jvp(n, k)/h1vp(n, k)*hankel1(n, k)*np.cos(n*th)
    def rim(e): b = np.abs(np.hypot(e["x"], e["y"])-1) < 1e-3; a = np.arctan2(e["y"][b], e["x"][b]); o = np.argsort(a); return np.degrees(a[o]), np.abs(e["u"][b]+np.exp(1j*k*e["x"][b]))[o]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.12, 1])); film = Film("sound_cylinder", "sound", fps=20); im = ax[0].imshow(T.real, origin="lower", extent=(-2.1, 2.1)*2, cmap=BOTH, vmin=-2, vmax=2, interpolation="bilinear"); ax[0].add_patch(plt.Circle((0, 0), 1, color="#C9D3D6")); ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].set_title("Sound pressure (wave comes from the left)", fontsize=11.5); fig.colorbar(im, ax=ax[0], shrink=.85, label="Pressure / incoming wave")
    ax[1].plot(np.degrees(th), np.abs(ex), color=ACC, lw=6, alpha=.45, label="Exact"); u, v = rim(d); ax[1].plot(u[::3], v[::3], "o", color=MAIN, mfc="none", ms=6, mew=1.4, label="FEniCSx"); u, v = rim(g); ax[1].plot(u[1::3], v[1::3], "x", color=INK, ms=5, mew=1.4, label="GetFEM"); ax[1].set_xticks([0, 45, 90, 135, 180], ["behind", "45", "90", "135", "in front"]); ax[1].set_ylim(0, 2.25); ax[1].set_xlim(0, 180); ax[1].set_xlabel("Position on the pillar [degrees]"); ax[1].set_title("Loudness on the pillar / incoming wave", fontsize=11.5); ax[1].legend(loc="lower right")
    for p in np.linspace(0, 6*np.pi, 91)[:-1]: im.set_data((T*np.exp(-1j*p)).real); film.add(fig)
    film.close(fig)


def crack_porous():
    sys.path.insert(0, R+"/benchmarks/crack_porous"); import porous as ex
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}crack_porous/"; f, g = (J(f"{w}{t}/porous.json") for t in ("fenicsx", "getfem")); F = np.load(w+"fenicsx/fields_porous.npz"); tri = Tr(F["x"], F["y"], F["cells"]); q = np.linspace(-3, 3, 361); v = np.linspace(0, 2.2, 133); X, Y = np.meshgrid(q, v); T = np.array(f["t"]); fig = plt.figure(figsize=(12, 5.6)); film = Film("crack_porous", "porous", fps=8); use = [i for i, t in enumerate(F["t"]) if 2e-5 < t < 400]; P = {}
    for i in use:
        for k in ("pull", "leak"): z = LI(tri, F[k][i])(np.abs(X)+1e-6, Y+1e-7).filled(0); P[k, i] = np.vstack([z[:0:-1], z])
    for i in use:
        t = F["t"][i]; fig.clear()
        for j, (k, n, lim) in enumerate((("leak", "Liquid under pressure leaks out of the crack", 1), ("pull", "Crack pushed open: pressure above and below, suction at the edge", .6))): a = fig.add_axes([.02, .5-.465*j, .5, .38]); im = a.imshow(P[k, i], origin="lower", extent=(-3, 3, -2.2, 2.2), cmap=BOTH, vmin=-lim, vmax=lim, interpolation="bilinear", aspect="auto"); o = np.interp(t, T, f["w"] if k == "pull" else np.zeros(len(T))) if k == "pull" else .12; s = np.linspace(-1, 1, 200); a.fill_between(s, -o/4*np.sqrt(1-s**2), o/4*np.sqrt(1-s**2), color="white", ec=INK, lw=1); a.set_xticks([]); a.set_yticks([]); a.set_title(n, fontsize=11.5); fig.colorbar(im, ax=a, label="Pressure in the pores", pad=.015)
        a = fig.add_axes([.62, .56, .36, .35]); a.axhline(f["early_exact"], color=ACC, lw=6, alpha=.4); a.axhline(f["late_exact"], color=ACC, lw=6, alpha=.4, label="Exact, start and end"); m = T <= t*1.001; a.semilogx(T[m], np.array(f["w"])[m], color=MAIN, lw=2.2, label="FEniCSx"); a.semilogx(np.array(g["t"])[m][::2], np.array(g["w"])[m][::2], "x", color=INK, ms=6, mew=1.5, label="GetFEM"); a.set_xlim(1e-6, 1e4); a.set_ylim(.55, 1.1); a.set_title("Opening of the crack when pushed", fontsize=11.5); a.legend(fontsize=9, loc="center left")
        a = fig.add_axes([.62, .1, .36, .33]); u = np.geomspace(1e-5, 1e-1, 50); a.loglog(u, 2*np.pi*ex.KAP/np.sqrt(np.pi*ex.CV*u), color="#7B5EA7", lw=6, alpha=.3, label="Flat wall (only at the start)"); a.axhline(ex.FLOW, color=ACC, lw=6, alpha=.4, label="Exact, end"); m = (T <= t*1.001) & (T > 1e-5); a.loglog(T[m], np.array(f["q"])[m], color=MAIN, lw=2.2); a.loglog(np.array(g["t"])[m][::2], np.array(g["q"])[m][::2], "x", color=INK, ms=6, mew=1.5); a.set_xlim(1e-6, 1e4); a.set_ylim(4, 1500); a.set_xlabel("Time (1 = liquid has crossed one crack radius)"); a.set_title("Leak rate out of the crack", fontsize=11.5); a.legend(fontsize=9, loc="upper right"); fig.text(.02, .965, f"Crack in a wet porous solid      time {t:.2g}", fontsize=13); film.add(fig, 2)
        if .02 < t < .05: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def drying_slice():
    sys.path.insert(0, R+"/benchmarks/drying_slice"); import drying as ex
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}drying_slice/"; f, g = (J(f"{w}{t}/drying.json") for t in ("fenicsx", "code_aster")); F = np.load(w+"fenicsx/fields_drying.npz"); q, v = np.linspace(-20, 20, 401), np.linspace(-5, 5, 101); s = np.linspace(-2.4, 2.4, 301); tri = {k: Tr(*F[k+"_x"].T) for k in ("slice", "spot")}; film = Film("drying_slice", "drying", fps=12); fig = plt.figure(figsize=(12, 6)); WET = LSC.from_list("wet", ["#F6E7D3", "#9CC7CC", "#0B6E7F", "#0A3A47"])
    def pic(k, i, x, y): X, Y = np.meshgrid(x, y); return LI(tri[k], F[k][i])(np.clip(np.abs(X), 1e-6, x[-1]-1e-6), np.clip(np.abs(Y), 1e-6, y[-1]-1e-6)).filled(0)
    A = [i for i, t in enumerate(F["slice_t"]) if t > .02]; B = np.linspace(0, len(F["spot_t"])-1, len(A)).astype(int); T, S = np.array(f["slice"]["t"]), np.array(f["spot"]["t"]); u = np.geomspace(.02, 24, 60); L_ = np.array([ex.left(a) for a in u]); C_ = np.array([ex.water(0, 0, a) for a in u]); half = A[int(.62*len(A))]
    for i, j in zip(A, B):
        t, z = F["slice_t"][i], F["spot_t"][j]; fig.clear()
        a = fig.add_axes([.06, .57, .5, .3]); im = a.imshow(pic("slice", i, q, v), origin="lower", extent=(-20, 20, -5, 5), cmap=WET, vmin=0, vmax=1, interpolation="bilinear"); a.set_title(f"Slice, cut through the middle      after {t:.1f} h" if t >= 1 else f"Slice, cut through the middle      after {60*t:.0f} min"); a.set_ylabel("mm"); fig.colorbar(im, ax=a, label="Water", pad=.015, shrink=.85)
        a = fig.add_axes([.64, .57, .33, .34]); m = T <= t*1.001; a.plot(u, L_, color=ACC, lw=7, alpha=.4, label="Exact"); a.plot(u, C_, color=ACC, lw=7, alpha=.4); a.semilogx(T[m][1:], np.array(f["slice"]["left"])[m][1:], color=MAIN, lw=2.2, label="FEniCSx"); a.plot(T[m][1:], np.array(f["slice"]["centre"])[m][1:], color=MAIN, lw=2.2)
        for k in ("left", "centre"): a.plot(np.array(g["slice"]["t"])[m][1::12], np.array(g["slice"][k])[m][1::12], "x", color=INK, ms=6, mew=1.5, label="code_aster" if k == "left" else None)
        a.text(1.7, .93, "in the middle", color=MUTED, fontsize=9.5); a.text(.35, .62, "in the whole slice", color=MUTED, fontsize=9.5, ha="right"); a.set_xlim(.02, 24); a.set_ylim(0, 1.07); a.set_xticks([.1, 1, 10], ["0.1", "1", "10"]); a.set_xlabel("Hours"); a.set_title("Water left in the slice"); a.legend(fontsize=9, loc="lower left")
        a = fig.add_axes([.08, .06, .36, .4]); p = pic("spot", j, s, s); im = a.imshow(p, origin="lower", extent=(-2.4, 2.4, -2.4, 2.4), cmap=WET, vmin=0, vmax=p.max(), interpolation="bilinear"); h = np.linspace(0, 2*np.pi, 200); e = float(ex.edge(z)); a.plot(e*np.cos(h), e*np.sin(h), "--", color=ACC, lw=2); a.set_xticks([]); a.set_yticks([]); a.set_title(f"Wet spot      time {z:.1f}"); a.text(2.55, 1.6, "exact edge", color=ACC, fontsize=10); a.text(2.55, -2.2, "Colours are scaled\nto the wettest place", color=MUTED, fontsize=9)
        a = fig.add_axes([.64, .1, .33, .32]); r = np.linspace(0, 2.4, 300); k = np.where(F["spot_x"][:, 1] < 1e-9)[0]; k = k[np.argsort(F["spot_x"][k, 0])]
        for l, c in ((0, MUTED), (j, MAIN)): zz = F["spot_t"][l]; a.plot(r, ex.spot(r, zz), color=ACC, lw=7, alpha=.4, label="Exact" if l == j else None); a.plot(F["spot_x"][k, 0], F["spot"][l][k], color=c, lw=2, label="FEniCSx, now" if c == MAIN else "FEniCSx, start")
        a.set_xlim(0, 2.4); a.set_ylim(-.003, .105); a.set_xlabel("Distance from the middle"); a.set_title("Water in the spot"); a.legend(fontsize=9); film.add(fig)
        if i == half: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def cylinder_two_tools():                                   # both tools at the same moment of the lift cycle
    w = f"{W}cylinder_vortices/"; G = "grid96" if os.path.exists(w+"openfoam/grid96.json") else "grid48"; q = J(f"{w}openfoam/{G}.json"); h = np.load(w+"fenicsx/cylinder_fine.npy"); n = int(G[4:]); m, k = round(1.6*n), 3*n; T = sorted((float(a), a) for a in os.listdir(f"{w}openfoam/{G}") if re.fullmatch(r"[\d.]+", a) and float(a) > 5.4)
    H, r, c = .41, .05, .2; g = (1-(1/20)**(1/(m-1)*(np.arange(m+1))))/(1-(1/20)**(m/(m-1))); s = np.linspace(0, 1, n+1); C = [(0, 0), (H, 0), (H, H), (0, H)]; blocks = []
    for i in range(4): a, b = np.array(C[i]), np.array(C[(i+1) % 4]); A = a+(b-a)*s[:, None]; th = -3*np.pi/4+i*np.pi/2+s*np.pi/2; I = c+r*np.c_[np.cos(th), np.sin(th)]; blocks.append(A[None]+(I-A)[None]*g[:, None, None])
    v = 2**(1/(k-1)*np.arange(k+1)); x = H+(2.2-H)*(v-1)/(v[-1]-1); blocks.append(np.stack(np.meshgrid(x, H*s), -1)); vort = lambda t: np.array(re.findall(r"\(\S+ \S+ (\S+)\)", re.search(r"internalField.*?\n\(\n(.*?)\n\)\s*;", open(f"{w}openfoam/{G}/{t}/vorticity").read(), re.S)[1]), float)
    up = lambda t, l: t[1:][(l[:-1] < 0) & (l[1:] >= 0)]; t, l, dr = (np.array(q[z]) for z in ("t", "cl", "cd")); t0, t1 = up(t, l)[0], up(h[h[:, 0] > 5.4, 0], h[h[:, 0] > 5.4, 2])[0]; fig, ax = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True, gridspec_kw=dict(height_ratios=[1.6, 1, 1])); film = Film("cylinder_vortices", "two_tools", fps=12); V = {}
    for j, (z, name) in enumerate(T):
        o = vort(name); p = 0; a = ax[0]; a.clear()
        for b in blocks: e = (b.shape[0]-1)*(b.shape[1]-1); im = a.pcolormesh(b[..., 0], b[..., 1], o[p:p+e].reshape(b.shape[0]-1, b.shape[1]-1), cmap=BOTH, vmin=-25, vmax=25, rasterized=True); p += e
        a.set_aspect("equal"); a.set_axis_off(); a.set_title("Rotation of the flow behind the cylinder, OpenFOAM")
        for a, col, band, y, name_, lim in ((ax[1], 2, (.99, 1.01), l, "Lift", (-1.3, 1.6)), (ax[2], 1, (3.22, 3.24), dr, "Drag", (3.1, 3.3))):
            a.clear(); a.axhspan(*band, color=ACC, alpha=.45, lw=0, label="Published range of the maximum"); a.plot(h[:, 0]-t1, h[:, col], color=MAIN, lw=2.2, label="FEniCSx"); a.plot(t-t0, y, "--", color=INK, lw=1.6, label="OpenFOAM"); a.axvline(z-t0, color=MUTED, lw=1); a.set_xlim(0, t[-1]-t0); a.set_ylim(*lim); a.set_title(name_+" coefficient")
        ax[1].legend(fontsize=9, ncol=3, loc="upper right"); ax[1].set_xticklabels([]); ax[2].set_xlabel("Time [s]"); film.add(fig)
        if j == len(T)//2: fig.savefig(film.f+".png", dpi=150)
    film.close()


def magnet_wire():
    sys.path.insert(0, R+"/benchmarks/magnet_wire"); import magnet as ex
    w = f"{W}magnet_wire/"; F = np.load(w+"fenicsx/fields_magnet.npz"); f, g = (J(f"{w}{t}/magnet.json")["rows"] for t in ("fenicsx", "mfem")); X, Y = np.meshgrid(np.linspace(0, 7, 281), np.linspace(-4, 7, 441)); L_ = np.arange(-40, 41)*.02; fig = plt.figure(figsize=(12, 5.4));
    def panel(x0, a, b, d, mu, t):
        q = fig.add_axes([x0, .08, .29, .78]); im = q.pcolormesh(np.r_[-X[0, :0:-1], X[0]], Y[:, 0], np.c_[b[:, :0:-1], b], cmap=FLOW, vmin=0, vmax=.3, shading="gouraud"); q.contour(np.r_[-X[0, :0:-1], X[0]], Y[:, 0], np.c_[a[:, :0:-1], a], levels=np.sort(a[120, 0]+L_), colors=INK, linewidths=.7, linestyles="solid"); q.fill_between([-7, 7], -4, 0, color="#8A9BA1", alpha=.45, lw=0); q.add_patch(plt.Circle((0, d), 1, fc=ACC, ec=INK)); q.annotate("", (0, d-1-1.6*min(1, ex.force(d, mu)*16)), (0, d-1+.35), arrowprops=dict(arrowstyle="-|>", color="#B8370D", lw=3)); q.set_xlim(-6, 6); q.set_ylim(-4, 7); q.set_aspect("equal"); q.set_xticks([]); q.set_yticks([]); q.set_title(t, fontsize=11.5); q.text(-5.7, -3.6, "iron", fontsize=11); return im
    for mu, t in ((3., "Weak iron (permeability 3)"), (1000., "Strong iron (permeability 1000)")): panel(.03 if mu < 9 else .34, F[f"a{mu:g}"], F[f"b{mu:g}"], 2., mu, t)
    a = fig.add_axes([.71, .13, .27, .72]); d = np.linspace(1.05, 5, 100)
    for mu, c in ((3., MAIN), (1000., "#7B5EA7")): a.plot(d, ex.force(d, mu), color=c, lw=7, alpha=.3, label=f"Exact, permeability {mu:g}")
    a.plot([r["d"] for r in f], [r["wire"] for r in f], "o", mfc="none", mec=INK, ms=10, mew=1.6, label="FEniCSx"); a.plot([r["d"] for r in g], [r["wire"] for r in g], "x", color=ACC, ms=7, mew=2, label="MFEM"); a.set_ylim(0, .08); a.set_xlim(1, 5); a.set_xlabel("Distance to the iron / wire radius"); a.set_title("Pull on the wire (scaled)", fontsize=11.5); a.legend(fontsize=9.5); fig.text(.03, .94, "A wire with a current is pulled towards iron; lines: magnetic field", fontsize=13); picture("magnet_wire", "pull", fig)


def radiation_fin():
    sys.path.insert(0, R+"/benchmarks/radiation_fin"); import radiation as ex
    f, g = (J(f"{W}radiation_fin/{t}/radiation.json") for t in ("fenicsx", "code_aster")); x, T = (np.array(f["fin"][k]) for k in "xT"); t, b = np.array(f["ball"]["t"]), np.array(f["ball"]["surface"]); xe = np.linspace(0, ex.LONG, 60); Te = ex.fin(xe); fig = plt.figure(figsize=(12, 5.4)); film = Film("radiation_fin", "radiation", fps=15); HOT_ = LSC.from_list("hot", ["#0A3A47", "#7A2A3A", "#C93F12", "#FF7A3D", "#FFD9A0", "#FFFBEF"]); th = np.linspace(0, 2*np.pi, 100); n = np.arange(12)*np.pi/6
    for q in np.r_[np.linspace(0, 3000, 101)]:
        fig.clear(); a = fig.add_axes([.04, .58, .4, .26]); im = a.imshow(np.repeat(np.interp(np.linspace(0, .3, 300), x, T)[None], 10, 0), extent=(0, 30, -1, 1), aspect="auto", cmap=HOT_, vmin=250, vmax=1000); a.set_ylim(-3.2, 3.2); a.set_xlim(-1, 31); a.set_axis_off(); a.set_title("Fin, root at 400 K, radiates into space", fontsize=11.5)
        for z in range(1, 30, 3): h = 1.9*(np.interp(z/100, x, T)/400)**4; [a.annotate("", (z, s*(1.1+h)), (z, s*1.1), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.4)) for s in (1, -1)]
        a = fig.add_axes([.52, .57, .45, .3]); a.plot(100*xe, Te, color=ACC, lw=7, alpha=.4, label="Exact"); a.plot(100*x, T, color=MAIN, lw=2.2, label="FEniCSx"); a.plot(100*np.array(g["fin"]["x"])[::20], np.array(g["fin"]["T"])[::20], "x", color=INK, ms=6, mew=1.5, label="code_aster"); a.set_xlabel("Distance from the root [cm]"); a.set_title("Temperature of the fin [K]", fontsize=11.5); a.legend(fontsize=9.5)
        c = float(np.interp(q, t, b)); a = fig.add_axes([.12, .05, .24, .42]); a.set_aspect("equal"); a.add_patch(plt.Circle((0, 0), 1, fc=HOT_((c-250)/750), ec=INK)); h = .9*(c/1000)**4
        for k in n: h > .03 and a.annotate("", (np.cos(k)*(1.12+h), np.sin(k)*(1.12+h)), (np.cos(k)*1.08, np.sin(k)*1.08), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.4))
        a.text(0, 0, f"{c:.0f} K", ha="center", va="center", fontsize=13, color="white" if c < 750 else INK); a.set_xlim(-2.1, 2.1); a.set_ylim(-2.1, 2.1); a.set_axis_off(); a.set_title(f"Copper ball, 2 cm wide      {q/60:4.1f} min", fontsize=11.5)
        m = t <= q+1e-9; a = fig.add_axes([.52, .1, .45, .32]); a.plot(t/60, ex.ball(t), color=ACC, lw=7, alpha=.4); a.plot(t[m]/60, b[m], color=MAIN, lw=2.2); a.plot(np.array(g["ball"]["t"])[m][::15]/60, np.array(g["ball"]["surface"])[m][::15], "x", color=INK, ms=6, mew=1.5); a.set_xlim(0, 50); a.set_ylim(250, 1030); a.set_xlabel("Time [min]"); a.set_title("Temperature of the ball [K]", fontsize=11.5); fig.text(.04, .94, "Cooling by heat radiation only", fontsize=13); film.add(fig)
        if 700 < q < 725: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def reaction_front():
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}reaction_front/"; f, g = (J(f"{w}{t}/front.json") for t in ("fenicsx", "mfem")); F = np.load(w+"mfem/fields_front.npz"); M = [[float(r[k]) for k in ("tube", "flow", "front")] for r in table("reaction_front/data/fronts.csv")]; film = Film("reaction_front", "front", fps=12); fig = plt.figure(figsize=(12, 6)); COL = {3.: "#7B5EA7", 5.8: ACC, 8.8: MAIN}; L_ = 45
    zz, rr = np.linspace(-L_, L_, 541), np.linspace(-8.75, 8.75, 121); Z, Y = np.meshgrid(zz, rr); P = {}
    for e in (-5, 5): x = F[f"C{e}_x"]; k = np.abs(x[:, 0]) < L_+3; tri = Tr(x[k, 0], np.round(x[k, 1], 9)); P[e] = [LI(tri, c[k])(Z, np.clip(np.abs(Y), 1e-6, 8.8-1e-6)).filled(0) for c in F[f"C{e}"]]
    for j in range(0, 80):
        t = (j+1)/2; fig.clear()
        for i, (e, n) in enumerate(((-5, "Flow against the front"), (5, "Flow with the front"))):
            a = fig.add_axes([.03, .55-.44*i, .48, .3]); a.imshow(P[e][j], origin="lower", extent=(-L_, L_, -8.8, 8.8), cmap=FLOW, vmin=0, vmax=1, aspect="auto", interpolation="bilinear"); a.contour(zz, rr, P[e][j], levels=[.5], colors=[ACC], linewidths=2); a.set_xticks([]); a.set_yticks([]); h = g["history"][str(e)]; v = np.interp(t, h["t"], h["front"]); a.set_title(f"{n}, 5 x as fast      front speed {v:5.2f}", fontsize=11.5); [s.set_visible(True) for s in a.spines.values()]
            for y in (-6, -3, 0, 3, 6): q = 9*(1-(y/8.8)**2)*np.sign(e); a.annotate("", (-38+q+(9 if e < 0 else 0), y), (-38+(9 if e < 0 else 0), y), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.6))
        fig.text(.03, .045, "dark: reacted      orange line: half reacted      view moves with the front", color=MUTED, fontsize=9.5)
        a = fig.add_axes([.58, .11, .4, .76]); a.axhline(0, color="#C9D3D6", lw=1); a.axvline(0, color="#C9D3D6", lw=1)
        for A, c in COL.items(): q = f["tubes"][f"{A:g}"]; a.plot(q["flow"], q["front"], color=c, lw=2.2, label=f"Tube radius {A:g} front widths"); p = np.array([m[1:] for m in M if m[0] == A]); a.plot(p[:, 0], p[:, 1], "o", mfc="white", mec=c, ms=5.5, mew=1.5)
        for e in (-10, -5, 5): a.plot(e, g[f"front_8.8_{e}"], "x", color=INK, ms=9, mew=2.4, label="MFEM" if e == 5 else None)
        a.plot([], [], color=MUTED, lw=2.2, label="Lines: FEniCSx"); a.plot([], [], "o", mfc="white", mec=MUTED, mew=1.5, label="Measured, Leconte et al. 2003"); a.set_xlim(-11.6, 7); a.set_ylim(-7.5, 13); a.set_xlabel("Mean flow / front speed without flow (negative: against the front)"); a.set_title("Speed of the front / speed without flow", fontsize=11.5); a.legend(fontsize=9, loc="upper left"); fig.text(.03, .94, f"A chemical reaction runs through a tube      time {t:4.1f}", fontsize=13); film.add(fig)
        if j == 60: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 15); film.close()


def crack_wet_gel():
    sys.path.insert(0, R+"/benchmarks/crack_wet_gel"); import gel as ex
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}crack_wet_gel/"; f, g = (J(f"{w}{t}/gel.json") for t in ("fenicsx", "getfem")); F = np.load(w+"fenicsx/fields_gel.npz"); T = Tr(F["x"][:, 0], F["x"][:, 1], F["tri"]); q, v = np.linspace(-5, 5, 501), np.linspace(-3, 3, 301); X, Y = np.meshgrid(q, v); fig = plt.figure(figsize=(12, 6.4)); s = np.linspace(-5, 0, 200)
    for j, (k, n) in enumerate((("grow", "Crack grows to the right"), ("hold", "Crack stands still, just loaded"))):
        a = fig.add_axes([.03, .5-.46*j, .46, .38]); z = LI(T, F[k+"_2"])(X, np.abs(Y)+1e-9).filled(0); im = a.imshow(z, origin="lower", extent=(-5, 5, -3, 3), cmap=BOTH, vmin=-.4, vmax=.4, aspect="auto", interpolation="bilinear"); c = f["curves"][k]["2"]; o = np.interp(-s, c["x"] if c["x"][0] > 0 else -np.array(c["x"]), c["uy"])*.35; a.fill_between(s, -o, o, color="white", ec=INK, lw=1.2); a.set_xticks([]); a.set_yticks([]); a.set_title(n, fontsize=11.5); fig.colorbar(im, ax=a, label="Pressure (blue: suction)", pad=.015)
        k == "grow" and a.annotate("", (1.9, 0), (.35, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.2))
    a = fig.add_axes([.58, .1, .4, .74]); k = np.geomspace(.8, 60, 100); a.semilogx(k, np.sqrt(2*(1-ex.nu(k))), color=ACC, lw=7, alpha=.4, label="Standing, exact"); a.semilogx(list(ex.PAPER), list(ex.PAPER.values()), "_", color=ACC, ms=26, mew=4, alpha=.7, label="Growing, Noselli et al. 2016")
    for l, c in (("grow", MAIN), ("hold", "#7B5EA7")): a.plot(ex.KG, [f[f"{l}_{x:g}"] for x in ex.KG], "o", mfc="none", mec=c, ms=10, mew=2, label=("Growing" if l == "grow" else "Standing")+", FEniCSx"); a.plot(ex.KG, [g[f"{l}_{x:g}"] for x in ex.KG], "x", color=INK, ms=6, mew=1.6, label="GetFEM" if l == "hold" else None)
    a.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.set_ylim(.97, 1.85); a.set_xlabel("Bulk modulus / shear modulus of the drained gel"); a.set_title("Shielding: load far away / load at the tip", fontsize=11); a.legend(fontsize=9.5); fig.text(.03, .945, "Crack in a wet gel: liquid is sucked towards the tip and shields it", fontsize=13); picture("crack_wet_gel", "gel", fig)


def viscoelastic_drag():
    f, g = J(f"{R}/benchmarks/viscoelastic_cylinder/fenicsx/results/viscoelastic_log_h0.03_a0.0.json")["rows"], J(f"{W}viscoelastic_cylinder/getfem/visco.json")["rows"]; P = {.1: 130.36, .2: 126.62, .3: 123.19, .4: 120.59, .5: 118.83, .6: 117.78, .7: 117.32}; fig, (x, y) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True); x.plot(list(P), list(P.values()), color=ACC, lw=7, alpha=.4, label="Published, Fan et al. 1999"); x.plot([r["Wi"] for r in f if r["Wi"] < .75], [r["K"] for r in f if r["Wi"] < .75], "o", mfc="none", mec=MAIN, ms=9, mew=1.8, label="FEniCSx (logarithm)"); x.plot([r["Wi"] for r in g], [r["K"] for r in g], "x", color=INK, ms=6, mew=1.8, label="GetFEM (square root)"); x.set_xlabel("Weissenberg number (how elastic the liquid is)"); x.set_title("Drag of the cylinder: elasticity makes it smaller"); x.legend(fontsize=9)
    for q, m, c, n in ((f, "o-", MAIN, "FEniCSx"), (g, "x-", INK, "GetFEM")): y.plot([r["Wi"] for r in q if round(r["Wi"], 2) in P], [100*(r["K"]/P[round(r["Wi"], 2)]-1) for r in q if round(r["Wi"], 2) in P], m, color=c, mfc="none", label=n)
    y.axhline(0, color=ACC, lw=6, alpha=.4); y.set_ylim(-.2, .2); y.set_xlabel("Weissenberg number"); y.set_title("Difference from the published drag [%]"); y.legend(fontsize=9); picture("viscoelastic_cylinder", "drag", fig)


def melting_two_tools():
    f, g = J(f"{R}/benchmarks/melting_wax/fenicsx/results/melt_flow_112_0.5_0.002_1e-14_0.01.json"), J(f"{R}/benchmarks/melting_wax/openfoam/results/flow.json"); M = [(float(q["time"]), 15*float(q["x"]), 15*float(q["y"])) for q in table("melting_wax/data/front_okada1984.csv")]; fig, x = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    for t, k, c in ((40, "front_40", MAIN), (79, "front_end", "#7B5EA7")): P = np.array([m[1:] for m in M if m[0] == t]); x.plot(P[:, 0], P[:, 1], "o", mfc="white", mec=ACC, mew=1.6, ms=6, label="Measured, Okada 1984" if t == 40 else None); x.plot(15*np.array(f[k]), 15*np.array(f["y"]), color=c, lw=2.2, label=f"FEniCSx, {t*22.5/60:.0f} min"); x.plot(15*np.array(g[k]), 15*np.array(g["y"]), "--", color=INK, lw=1.6, label="OpenFOAM" if t == 40 else None)
    x.set_xlim(0, 15); x.set_ylim(0, 15); x.set_aspect("equal"); x.set_xlabel("Distance from the hot wall [mm]"); x.set_ylabel("Height [mm]"); x.set_title("Melt front of the wax, two tools and experiment"); x.legend(fontsize=9, loc="lower right"); picture("melting_wax", "two_tools", fig)


def crack_two_tools():
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI
    w = f"{W}crack_kalthoff2000/"; a, b = np.load(w+"fenicsx/fields_plate_32.5_256.npz"), np.load(w+"getfem/fields_plate_32.5_.35.npz"); q = np.linspace(.05, 99.95, 500); X, Y = np.meshgrid(q, q); fig, ax = plt.subplots(1, 2, figsize=(10, 5.2), constrained_layout=True); film = Film("crack_kalthoff2000", "two_tools", fps=12); oa = np.lexsort((a["x"][:, 0].round(6), a["x"][:, 1].round(6))); mm = int(len(oa)**.5); tb = Tr(b["x"][:, 0]*1e3, b["x"][:, 1]*1e3, b["tri"]); sq = np.linspace(0, 100, mm)
    for i, t in enumerate(a["t"]):
        j = int(np.argmin(abs(b["t"]-t)))
        for x, n in zip(ax, ("FEniCSx, square cells", "GetFEM, irregular triangles")):
            x.clear()
            if n[0] == "F": im = x.imshow(a["v"][i][oa].reshape(mm, mm)/32.5, origin="lower", extent=(0, 100, 0, 100), cmap=FLOW, vmin=0, vmax=1, interpolation="bilinear"); D = a["d"][i][oa].reshape(mm, mm); D.max() > .75 and x.contourf(sq, sq, D, levels=[.75, 1.5], colors=[ACC])
            else: x.tripcolor(tb, b["v"][j]/32.5, cmap=FLOW, vmin=0, vmax=1, shading="gouraud"); b["d"][j].max() > .75 and x.tricontourf(tb, b["d"][j], levels=[.75, 1.5], colors=[ACC])
            x.plot([0, 50], [25.2, 25.2], color=INK, lw=2); x.plot([50, 50+75*np.cos(np.radians(70))], [25.2, 25.2+75*np.sin(np.radians(70))], ":", color=INK, lw=1.3); x.text(62, 86, "about 70 degrees\n(measured)", fontsize=9, ha="right"); x.annotate("", (0, 12), (-9, 12), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2)); x.set_xlim(-10, 100.5); x.set_ylim(-.5, 100.5); x.set_aspect("equal"); x.set_axis_off(); x.set_title(n)
        fig.suptitle(f"Steel plate hit at 32.5 m/s, two tools          {t*1e6:3.0f} microseconds", x=.01, ha="left", fontsize=12.5)
        if i == 0: fig.colorbar(im, ax=ax, label="Speed / projectile speed", shrink=.7)
        film.add(fig)
    fig.savefig(film.f+".png", dpi=150); film.add(fig, 15); film.close()


def flag_two_tools():
    from matplotlib.tri import Triangulation as Tr
    w = f"{W}flag_flapping/"; h = np.load(w+"fenicsx/flag_fsi2_neo.npy"); more = w+("more/" if os.path.exists(w+"more/fields_flag.npz") else "getfem/"); d = np.load(more+"fields_flag.npz"); g = J(more+"flag.json"); t1 = float(d["shots"][-1][0]); X, S, nv, T = d["x"], d["shots"], int(d["nv"]), d["tri"]; sub = lambda t: np.vstack([t[:, k] for k in ([0, 1, 3], [1, 2, 4], [3, 4, 5], [1, 4, 3])]); Tl, Tb = sub(T[~d["solid"]]), sub(T[d["solid"]]); fig, (x, y) = plt.subplots(2, 1, figsize=(10, 5.6), constrained_layout=True, gridspec_kw=dict(height_ratios=[1.7, 1])); film = Film("flag_flapping", "two_tools", fps=12); tg, ug = np.array(g["t"]), 1e3*np.array(g["uy"])
    for i, s in enumerate(S):
        t, v, u = float(s[0]), s[1:1+nv].reshape(-1, 2), s[1+nv:1+2*nv].reshape(-1, 2); P = X+u; x.clear(); y.clear(); im = x.tripcolor(Tr(P[:, 0], P[:, 1], Tl), np.hypot(*v.T), cmap=FLOW, vmin=0, vmax=2.4, shading="gouraud"); x.tripcolor(Tr(P[:, 0], P[:, 1], Tb), np.zeros(len(X)), cmap=LSC.from_list("o", [ACC, ACC])); x.add_patch(plt.Circle((.2, .2), .05, color="#C9D3D6", zorder=3)); x.set_xlim(0, 1.6); x.set_ylim(0, .41); x.set_aspect("equal"); x.set_axis_off(); x.set_title(f"Flapping flag, GetFEM          {t:5.2f} s")
        for r in (81.6+1.27, -81.6+1.27): y.axhline(r, color=ACC, lw=5, alpha=.4, label="Published swing" if r > 0 else None)
        y.plot(h[:, 0], 1e3*h[:, 2], color=MAIN, lw=2.2, label="FEniCSx"); k = (tg > 13) & (tg <= t+1e-6); y.plot(tg[k][::4], ug[k][::4], "x", color=INK, ms=5, mew=1.4, label="GetFEM"); y.set_xlim(13, t1); y.set_ylim(-105, 125); y.set_ylabel("Tip [mm]"); y.set_xlabel("Time [s]"); y.legend(loc="upper right", ncol=3, fontsize=9)
        if i == 0: fig.colorbar(im, ax=x, label="Speed [m/s]", shrink=.8)
        film.add(fig)
        if i == int(.8*len(S)): fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def drying_banana():
    w = f"{W}drying_banana/"; f, g = (J(f"{w}{t}/banana.json")["runs"] for t in ("fenicsx", "getfem")); F = np.load(w+"fenicsx/fields_banana.npz"); R_ = table("drying_banana/data/banana.csv"); m, wa, co, te = (np.array([float(r[k]) for r in R_]) for k in ("minutes", "water", "comsol", "temperature")); X = F["x"]*1e3; ix = np.lexsort((X[:, 0].round(7), X[:, 1].round(7))); nx = len(np.unique(X[:, 0].round(7))); r, z = X[ix, 0].reshape(-1, nx)[0], X[ix, 1].reshape(-1, nx)[:, 0]; full = lambda a: (lambda q: np.vstack([q[:0:-1], q]))((lambda q: np.hstack([q[:, :0:-1], q]))(a[ix].reshape(-1, nx))); rr, zz = np.r_[-r[:0:-1], r], np.r_[-z[:0:-1], z]
    fig = plt.figure(figsize=(12, 6)); film = Film("drying_banana", "banana", fps=12); WET = LSC.from_list("wet", ["#F6E7D3", "#9CC7CC", "#0B6E7F", "#0A3A47"]); t = F["t0.7"]; use = sorted({int(np.argmin(abs(t-q))) for q in np.r_[np.linspace(0, 1800, 25), np.linspace(1900, 30000, 75)]})
    for i in use:
        fig.clear(); q = t[i]/60
        for k, (key, n, cm, lim, lab) in enumerate((("M0.7", "Water", WET, (0, 4), "kg / kg dry"), ("T0.7", "Temperature", HEAT, (10, 60), "degrees C"))): a = fig.add_axes([.04, .56-.45*k, .42, .26]); im = a.pcolormesh(rr, zz, full(F[key][i]), cmap=cm, vmin=lim[0], vmax=lim[1], shading="gouraud"); a.set_aspect(2.2); a.set_xlabel("mm"); a.set_yticks([-2, 0, 2]); a.set_title(n+" in the slice (height enlarged)", fontsize=11.5); fig.colorbar(im, ax=a, label=lab, shrink=.9, pad=.02)
        for k, (v, y, d, n) in enumerate(((".7", "water", wa, "Water, kg per kg dry banana"), (".5", "temp", te, "Temperature, degrees C"))):
            a = fig.add_axes([.56, .56-.45*k, .42, .33]); u = f["0"+v]; h = np.array(u["t"])/60; s = h <= q+1e-9; a.plot(m, d, "o", mfc="white", mec=ACC, mew=1.7, ms=6, label="Measured, Kumar et al."); k == 0 and a.plot(m, co, ":", color=MUTED, lw=1.8, label="Their COMSOL calculation"); a.plot(h[s], np.array(u[y])[s], color=MAIN, lw=2.2, label="FEniCSx"); o = g["0"+v]; hg = np.array(o["t"])/60; sg = [int(np.argmin(abs(hg-b))) for b in np.arange(10, 500, 35) if b <= q]; a.plot(hg[sg], np.array(o[y])[sg], "x", color=INK, ms=6, mew=1.5, label="GetFEM"); a.set_xlim(-5, 510); a.set_ylim(*((0, 4.2) if k == 0 else (8, 62))); a.set_title(n, fontsize=11.5); a.set_xlabel("Minutes"); k == 0 and a.legend(fontsize=9)
        fig.text(.04, .945, f"Banana slices dry in air of 60 degrees          {q:5.0f} min", fontsize=13); film.add(fig)
        if 60 < q < 68: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def rubber_balloon():
    from matplotlib.tri import Triangulation as Tr
    w = f"{W}rubber_balloon/"; f, g = (J(f"{w}{t}/balloon.json")["runs"] for t in ("fenicsx", "getfem")); F = np.load(w+"fenicsx/fields_balloon.npz"); D = table("rubber_balloon/data/treloar1944.csv"); P, R_, L = (np.array([float(r[k]) for r in D]) for k in ("pressure", "radius", "stretch")); X, U = F["x"], F["ogden"]; o = np.lexsort((X[:, 0].round(6), X[:, 1].round(6))); nx = len(np.unique(X[:, 0].round(6))); g_ = X[o].reshape(-1, nx, 2); q = {k: np.array(v) for k, v in f["ogden"].items()}; mm = 735.56; fig = plt.figure(figsize=(12, 6.2)); film = Film("rubber_balloon", "balloon", fps=10)
    for i in list(range(0, len(U), 1)):
        fig.clear(); Y = g_+U[i][o].reshape(-1, nx, 2); s = 1+U[i][o].reshape(-1, nx, 2)[..., 0]/np.maximum(g_[..., 0], 1e-9); s[:, 0] = s[:, 1]; a = fig.add_axes([.01, .06, .46, .8])
        import matplotlib.collections as mc
        mrow = Y[len(Y)//2]; sm = s[len(Y)//2]
        for e in (1, -1):
            p = np.c_[e*mrow[:, 0], mrow[:, 1]]; a.plot(p[:, 0], p[:, 1], color=INK, lw=8, solid_capstyle="butt"); im = mc.LineCollection(np.stack([p[:-1], p[1:]], 1), array=(sm[1:]+sm[:-1])/2, cmap=HEAT, norm=plt.Normalize(1, 4.6), lw=5.5); a.add_collection(im); a.add_patch(plt.Rectangle((12 if e > 0 else -17, -2.6), 5, 5.4, color="#B9C2C6", zorder=5))
        a.annotate("", (0, max(2, .55*Y[-1, 0, 1])), (0, -4), arrowprops=dict(arrowstyle="-|>", color=MAIN, lw=2)); a.text(1, -3.6, "air", color=MAIN); a.set_xlim(-27, 27); a.set_ylim(-5, 42); a.set_aspect("equal"); a.set_axis_off(); fig.colorbar(im, ax=a, label="Stretch around the axis", shrink=.7, pad=.01)
        for k, (d, y, h, n) in enumerate(((P, "pressure", mm, "Pressure, mm of mercury"), (R_, "radius", .1, "Radius of curvature at the top, cm"))):
            a = fig.add_axes([.57, .57-.46*k, .41, .33]); a.plot(L, d, "o", mfc="white", mec=ACC, mew=1.8, ms=7, label="Measured, Treloar 1944"); u = q["stretch"][1:i+2]; a.plot(u, h*q[y][1:i+2], color=MAIN, lw=2.3, label="FEniCSx, three-term law"); z = np.array(f["neo"]["stretch"][1:]); a.plot(z, h*np.array(f["neo"][y][1:]), ":", color=MUTED, lw=1.6, label="One-number law"); z = np.array(g["ogden"]["stretch"]); c = (z <= u[-1]+1e-9) & (z > 1.02); a.plot(z[c][::4], h*np.array(g["ogden"][y])[c][::4], "x", color=INK, ms=6, mew=1.5, label="GetFEM"); a.set_xlim(.95, 4.7); a.set_ylim(*((0, 430) if k == 0 else (1, 4))); a.set_title(n, fontsize=11.5); a.set_xlabel("Stretch of the rubber at the top") if k else None; k == 0 and a.legend(fontsize=8.5, loc="lower right")
        fig.text(.03, .94, "A rubber sheet, 25 mm wide, is blown up like a balloon", fontsize=13); film.add(fig)
        if abs(q["stretch"][i+1]-3) < .06: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def fatigue_virkler1979():
    w = f"{W}fatigue_virkler1979/"; F = np.load(w+"fenicsx/fields_fatigue.npz"); f, g = (J(f"{w}{t}/fatigue.json") for t in ("fenicsx", "getfem")); D = table("fatigue_virkler1979/data/virkler1979.csv"); a, N, sd = (np.array([float(r[k]) for r in D]) for k in ("a_mm", "cycles", "sd")); from scipy.interpolate import LinearNDInterpolator as LN; X, Y = np.meshgrid(np.linspace(.02, 76.1, 230), np.linspace(.02, 59.9, 180)); A = F["a"]; Z = [LN(F["x"][i]+1e-9*np.arange(len(F["x"][i]))[:, None], F["s"][i])(X, Y) for i in range(len(A))]; fig = plt.figure(figsize=(12, 5.6)); film = Film("fatigue_virkler1979", "fatigue", fps=12); e = np.linspace(9, 49.8, 84)
    for b in e:
        i = min(max(np.searchsorted(A, b), 1), len(A)-1); q = (b-A[i-1])/(A[i]-A[i-1]); z = Z[i] if q > .5 else Z[i-1]; tip = A[i] if q > .5 else A[i-1]; fig.clear(); x = fig.add_axes([.03, .06, .42, .8]); im = x.imshow(np.vstack([np.hstack([z[::-1, ::-1], z[::-1]]), np.hstack([z[:, ::-1], z])]), origin="lower", extent=(-76.2, 76.2, -60, 60), cmap=HEAT, vmin=0, vmax=250, interpolation="bilinear"); x.plot([-tip, tip], [0, 0], color=INK, lw=2.5); x.set_xticks([]); x.set_yticks([]); n = np.interp(b, f["a"], f["cycles"]); x.set_title("Middle of the panel, 152 mm wide, at the largest load", fontsize=11.5); fig.colorbar(im, ax=x, label="Pull [MPa]", shrink=.75, extend="max"); [s.set_visible(False) for s in x.spines.values()]
        for s in (1, -1): x.annotate("", (0, s*59), (0, s*44), arrowprops=dict(arrowstyle="-|>", color=MAIN, lw=2.4))
        y = fig.add_axes([.57, .12, .41, .72]); y.fill_betweenx(np.r_[9, a], np.r_[0, N-2*sd]/1e3, np.r_[0, N+2*sd]/1e3, color=ACC, alpha=.22, lw=0, label="Two standard deviations"); y.plot(N/1e3, a, "o", mfc="white", mec=ACC, mew=1.8, ms=7, label="Mean of 68 panels, Virkler et al. 1979"); k = np.linspace(9, b, 60); y.plot(np.interp(k, f["a"], f["cycles"])/1e3, k, color=MAIN, lw=2.4, label="FEniCSx"); s = np.array(g["a"]) <= b; y.plot(np.array(g["cycles"])[s]/1e3, np.array(g["a"])[s], "x", color=INK, ms=6, mew=1.6, label="GetFEM"); y.set_xlim(0, 260); y.set_ylim(5, 52); y.set_xlabel("Thousand load cycles"); y.set_title("Half length of the crack [mm]", fontsize=11.5); y.legend(fontsize=9.5, loc="upper left"); fig.text(.03, .93, f"A crack grows with every load cycle          {n:,.0f} cycles", fontsize=13); film.add(fig)
        if 27 < b < 27.6: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 14); film.close()


def duct_flow():
    w = f"{W}duct_flow/openfoam/"; F = {k: np.load(f"{w}fields_{k}.npz")["u"] for k in ("delivered", "repaired", "ico")}; R = {k: J(f"{w}duct_{k}.json") for k in F}; nx, ny = F["ico"].shape[2], F["ico"].shape[1]; film = Film("duct_flow", "duct", fps=10); fig = plt.figure(figsize=(12, 5)); Yc = (np.arange(ny)+.5)/ny
    for q, i in enumerate(np.linspace(0, nx-3, 38).astype(int)):
        fig.clear()
        for j, (k, t) in enumerate((("delivered", "simpleFoam as delivered"), ("repaired", "simpleFoam repaired"))): x = fig.add_axes([.02+.25*j, .1, .235, .62]); im = x.imshow(F[k][:, :, i], origin="lower", extent=(0, 1, 0, 1), cmap=HEAT, vmin=0, vmax=2.1); x.set_xticks([]); x.set_yticks([]); r = R[k]; x.set_title(f"{t}\npressure drop {100*(r['drop']/r['drop_exact']-1):+.1f} %", fontsize=11.5); [s.set_visible(False) for s in x.spines.values()]
        c = fig.colorbar(im, cax=fig.add_axes([.52, .17, .01, .48])); c.set_label("Speed / mean speed", fontsize=9.5); y = fig.add_axes([.645, .15, .34, .57]); y.plot(Yc, F["delivered"][0, :, i], "-o", color=ACC, ms=5, lw=1.8, label="simpleFoam as delivered"); y.plot(Yc, F["repaired"][0, :, i], "-", color=MAIN, lw=2.4, label="simpleFoam repaired"); y.plot(Yc, F["ico"][0, :, i], "x", color=INK, ms=6, mew=1.5, label="icoFoam"); y.set_ylim(0, .62); y.set_xlabel("Across the duct"); y.set_title("Speed in the lowest row of cells", fontsize=11.5); y.legend(fontsize=9.5, loc="upper left", ncol=2)
        fig.text(.02, .92, f"Cross-section of a square duct, {2*(i+.5)/nx:.2f} side lengths behind the inlet", fontsize=13.5); film.add(fig)
        if q == 30: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 12); film.close()


def cylinder_3d():
    from scipy.interpolate import RegularGridInterpolator as RG; from scipy.spatial import cKDTree; w = f"{W}cylinder_3d/"; d = np.load(w+"fenicsx/fields_flow3d.npz"); tree = cKDTree(d["x"]); LN = lambda x: (lambda a, i: ((1/(a+1e-6)**3)[..., None]*d["u"][i]).sum(-2)/(1/(a+1e-6)**3).sum(-1)[..., None])(*tree.query(x, k=8)); X, Y, Z = np.linspace(0, 2.5, 251), np.linspace(0, .41, 42), np.linspace(0, .205, 21); G = np.stack(np.meshgrid(X, Y, Z, indexing="ij"), -1); u = LN(G); u[np.hypot(G[..., 0]-.5, G[..., 1]-.2) < .05] = 0; I = RG((X, Y, Z), u, bounds_error=False, fill_value=0)
    def vel(p): z = p[:, 2]; m = z > .205; q = p.copy(); q[m, 2] = .41-z[m]; v = I(q); v[m, 2] *= -1; return v
    r = np.random.default_rng(3); n = 2600; new = lambda k: np.c_[np.zeros(k), .41*r.random((k, 2))]; p = np.c_[1.5*r.random(n), .41*r.random((n, 2))]; p = p[np.hypot(p[:, 0]-.5, p[:, 1]-.2) > .055]; n = len(p); T = np.repeat(p[None], 9, 0); view = lambda q: np.c_[q[:, 0]+.42*q[:, 2], q[:, 1]+.33*q[:, 2]]; fig = plt.figure(figsize=(12, 6.4)); film = Film("cylinder_3d", "flow", fps=20); S = {t: sorted([J(g) for g in glob.glob(f"{w}{t}/flow3d_*.json")], key=lambda q: q["unknowns"]) for t in ("fenicsx", "openfoam")}; th = np.linspace(0, 2*np.pi, 60); ring = lambda z: view(np.c_[.5+.05*np.cos(th), .2+.05*np.sin(th), 0*th+z]); from matplotlib.collections import LineCollection
    for i in range(150):
        for _ in range(2): k = vel(p); p = p+.02*vel(p+.01*k)
        out = (p[:, 0] > 1.5) | (np.abs(k).sum(1) < 2e-3); p[out] = new(out.sum()); T = np.roll(T, 1, 0); T[0] = p; T[:, out] = p[out]
        if i < 20: continue
        fig.clear(); x = fig.add_axes([.01, .36, .98, .56]); s = np.linalg.norm(k, axis=1)
        E = [((0, 0, 0), (1.5, 0, 0)), ((0, 0, 0), (0, .41, 0)), ((0, .41, 0), (1.5, .41, 0)), ((0, 0, .41), (0, .41, .41)), ((0, .41, .41), (1.5, .41, .41)), ((0, 0, 0), (0, 0, .41)), ((0, .41, 0), (0, .41, .41)), ((1.5, .41, 0), (1.5, .41, .41)), ((1.5, 0, 0), (1.5, 0, .41)), ((1.5, 0, 0), (1.5, .41, 0)), ((1.5, 0, .41), (1.5, .41, .41)), ((0, 0, .41), (1.5, 0, .41))]
        for a, b in E: q = view(np.array([a, b], float)); x.plot(*q.T, color="#B9C2C6", lw=.9, zorder=0)
        far = p[:, 2] > .205; vT = np.stack([view(t) for t in T], 1); col = lambda m: dict(array=s[m], cmap=FLOW, norm=plt.Normalize(0, .42))
        x.add_collection(LineCollection(vT[far], lw=1.1, alpha=.55, zorder=1, **col(far))); a, b = ring(.41), ring(0); body = np.vstack([a, b]); from scipy.spatial import ConvexHull; x.fill(*body[ConvexHull(body).vertices].T, color="#D5DEE0", ec=INK, lw=1, zorder=2); x.fill(*b.T, color="#F3F6F6", ec=INK, lw=1, zorder=5); L = LineCollection(vT[~far], lw=1.5, zorder=4, **col(~far)); x.add_collection(L); x.set_xlim(-.02, 1.7); x.set_ylim(-.02, .57); x.set_aspect("equal"); x.axis("off")
        fig.text(.03, .94, "Water-like flow through a square channel with a cylinder across it, in 3D", fontsize=13.5); c = fig.colorbar(L, cax=fig.add_axes([.05, .2, .26, .022]), orientation="horizontal", label="Speed [m/s]")
        for j, (key, t) in enumerate((("cd_error", "Drag, difference from the published value [%]"), ("cl_error", "Lift [%]"))):
            y = fig.add_axes([.42+.31*j, .1, .24, .2])
            for t_, m, c_ in (("fenicsx", "o", MAIN), ("openfoam", "s", ACC)): y.loglog([q["unknowns"] for q in S[t_]], [abs(100*q[key]) for q in S[t_]], "-"+m, color=c_, ms=6, lw=1.8, label=dict(fenicsx="FEniCSx", openfoam="OpenFOAM")[t_])
            y.set_title(t, fontsize=10.5); y.set_xlabel("Unknowns", fontsize=9.5); y.tick_params(labelsize=9); j or y.legend(fontsize=9)
        film.add(fig)
        if i == 110: fig.savefig(film.f+".png", dpi=150)
    film.close()


def bubble_two_tools():                                     # the same bubble in two tools, half each
    from matplotlib.tri import LinearTriInterpolator as LI, Triangulation as Tr
    n = 24; n1, nz = int(1.25*n), 9*n; D = .02609; T0 = np.sqrt(D/9.81); w = f"{W}bubble_bhaga1981/"; m = {q["case"]: float(q["Re"]) for q in table("bubble_bhaga1981/data/bubble.csv")}; fig, ax = plt.subplots(1, 3, figsize=(10.6, 6.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.5])); film = Film("bubble_bhaga1981", "two_tools", fps=20); O = {c: list(foam(f"{w}openfoam/tank_{c}_24")) for c in "bd"}; F = {c: np.load(f"{w}fenicsx/fx_{c}_22.npz") for c in "bd"}; g, h = np.meshgrid(np.linspace(1e-4, 1.24, 160), np.linspace(.02, 7.9, 1000)); G = {c: [LI(Tr(*F[c]["x"].T), q)(g, h).filled(1) for q in F[c]["c"]] for c in "bd"}; U_ = dict(b=m["b"]*(266*(1/116)**3)**.25, d=m["d"]*(5.51*(1/116)**3)**.25); R_ = {c: (J(f"{w}openfoam/tank_{c}_24.json"), J(f"{w}fenicsx/fx_{c}_22.json")) for c in "bd"}
    for t in np.linspace(0, min(F[c]["t"][-1] for c in "bd"), 100):
        for x, c, col in zip(ax, "bd", (MAIN, MAIN)):
            tt = np.array([p[0] for p in O[c]])/T0; al = O[c][int(np.argmin(abs(tt-t)))][1][:n1*nz].reshape(nz, n1); x.clear(); x.set_facecolor("#D9E8EA"); x.contourf(-(np.arange(n1)+.5)/n, (np.arange(nz)+.5)/n, al, levels=[-1, .5], colors=["#FFFFFF"]); x.contour(-(np.arange(n1)+.5)/n, (np.arange(nz)+.5)/n, al, levels=[.5], colors=[INK], linewidths=1.3); k = int(np.argmin(abs(F[c]["t"]-t))); x.contourf(g, h, G[c][k], levels=[-2, 0], colors=["#FFFFFF"]); x.contour(g, h, G[c][k], levels=[0], colors=[ACC], linewidths=1.6); x.axvline(0, color=MUTED, lw=.8, ls=":"); x.set_aspect("equal"); x.set_xlim(-1.2, 1.2); x.set_ylim(.6, 7.2); x.set_xticks([-.6, .6], ["OpenFOAM", "FEniCSx"]); x.set_yticks([]); x.set_title(f"Liquid {c} ({'thick' if c == 'b' else 'thinner'})", fontsize=12); [x.spines[q].set_visible(False) for q in ("left", "bottom")]
        x = ax[2]; x.clear()
        for c, ls in (("b", "--"), ("d", "-")):
            o, f = R_[c]; x.axhline(m[c], color="#7B5EA7", lw=7, alpha=.3); x.text(.15, m[c]+.35, f"measured, liquid {c}", color="#7B5EA7", fontsize=10); to, vo = np.array(o["t"])/T0, np.array(o["v"])*float(o["Re"])/float(o["speed"]); q = to <= t; x.plot(to[q], vo[q], color=INK, ls=ls, lw=1.8, label=f"OpenFOAM, {c}"); tf, yf = np.array(f["t"]), np.array(f["y"]); s_ = 56; vf = (yf[s_:]-yf[:-s_])/(tf[s_:]-tf[:-s_]); tm = (tf[s_:]+tf[:-s_])/2; sc = f["Re_measured"]/U_[c]; q = tm <= t; x.plot(tm[q], vf[q]*sc, color=ACC, ls=ls, lw=2, label=f"FEniCSx, {c}")
        x.set_xlim(0, 7); x.set_ylim(0, 16.5); x.set_xlabel("Time / time scale of the bubble"); x.set_title("Rise speed (Reynolds number)", fontsize=12); x.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1, .3)); film.add(fig)
    film.add(fig, 15); film.close(fig)


def thread_anna2001():
    w = f"{W}thread_anna2001/fenicsx/"; Q = (("oil", "Plain oil", 3.01, 1., 3.5, ACC), ("sm1", "Oil + polymer 1", 1.556, 2.64, 1.5, MAIN), ("sm2", "Oil + polymer 2", 1.83, 2.55, 1.5, "#7B5EA7")); S = {q[0]: np.load(f"{w}shape_{q[0]}.npz") for q in Q}; C = {q[0]: J(f"{w}compare_{q[0]}.json") for q in Q}; M = [l.strip().split(",") for l in open(R+"/benchmarks/thread_anna2001/data/curves.csv") if l[0] in "oS"]; fig, ax = plt.subplots(1, 4, figsize=(12, 5.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1, 1.9])); film = Film("thread_anna2001", "threads", fps=16)
    tau = {k: (S[k]["t"]-1)/a/tc for k, _, tc, a, _, _ in Q}; end = max(t[-1] for t in tau.values()); T = np.r_[np.linspace(-.22, 0, 14), np.geomspace(.05, end, 110)]
    for t in T:
        for x, (k, n, tc, a, r0, col) in zip(ax, Q):
            x.clear(); u = tau[k]; i = int(np.argmin(abs(u-(t if t > 0 else t*(1/a/tc)/.22)))); r, z = S[k]["r"][i]*1e3/r0, S[k]["z"][i]*1e3/r0; H = z.max(); broken = t > u[-1]; cut = 1 if not broken else 0; x.fill_betweenx(z, -r, r, color=col, alpha=.9, lw=0); [x.add_patch(plt.Rectangle((-1.15, y), 2.3, .12, color="#4A5F66")) for y in (-.12, H)]; x.set_xlim(-1.25, 1.25); x.set_ylim(-.25, 2.95); x.set_aspect("equal"); x.set_axis_off(); x.set_title(n+("\nbroken" if broken else f"\nthinnest {S[k]['r'][i].min()*2e3:.2g} mm"), fontsize=11, color="#C93F12" if broken else INK)
            if broken: j = int(np.argmin(r)); x.plot([0], [z[j]], "o", color="white", ms=7, mec="#C93F12", mew=1.6)
        x = ax[3]; x.clear()
        for k, n, tc, a, r0, col in Q:
            c = C[k]; u, m = np.array(c["t"]), np.array(c["mid"])/c["D1"]; q = (u >= 0) & (u <= max(t, 0)); x.semilogy(u[q], m[q], color=col, lw=2.2, label=n+", computed"); f = {"oil": "oil", "sm1": "SM-1", "sm2": "SM-2"}[k]; p = np.array([(float(l[1]), float(l[2])) for l in M if l[0] == f]); x.semilogy(*p.T, "o", color=col, mfc="none", ms=6, mew=1.5, label=n+", measured") if len(p) else None
        x.set_xlim(0, max(32, t*1.06)); x.set_ylim(.004, 1.3); x.set_xlabel("Time after the plates stop / capillary time"); x.set_title("Diameter in the middle / diameter at the stop", fontsize=11.5); x.legend(fontsize=9, loc="upper right"); film.add(fig)
        if t <= 16 < t*1.072 and t > 0: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 18); film.close()


def grain_column():                                          # both tools release the same 4000 grains; colours: layers at the start. Below: how far the heaps run, against the law of the paper
    from matplotlib.collections import EllipseCollection; sys.path.insert(0, R+"/benchmarks/grain_column"); from grains import spread
    D = {t: np.load(f"{W}grain_column/{f}/fields_3_1.npz") for t, f in (("lammps", "lammps/n4000"), ("chrono", "chrono"))}; G = {"lammps": J(f"{W}grain_column/lammps/grains_8000.json"), "chrono": J(f"{W}grain_column/chrono/grains.json")}; film = Film("grain_column", "grains"); layers = np.array([matplotlib.colors.to_rgb(c) for c in (MAIN, "#7DB6BC", ACC, "#FFC08A", INK)]); T = np.arange(0, 84, .5); keep = 12.
    fig, ax = plt.subplots(3, 1, figsize=(9.4, 7.2), constrained_layout=True, gridspec_kw=dict(height_ratios=[1, 1, .95])); C = {}
    for x, (t, d), n in zip(ax, D.items(), ("LAMMPS: grains are stiff springs", "Chrono: grains are hard")):
        k = np.minimum((d["y"][0]/d["y"][0].max()*5).astype(int), 4); x.set_xlim(-225, 225); x.set_ylim(-1.5, 80); x.set_aspect("equal"); x.axis("off"); x.axhline(0, color=INK, lw=1.5); x.text(-223, 70, n, fontsize=12); C[t] = EllipseCollection(d["d"], d["d"], np.zeros(len(d["d"])), units="xy", offsets=np.c_[d["x"][0], d["y"][0]], transOffset=x.transData, facecolors=layers[k], edgecolors="none"); x.add_collection(C[t])
        for s in (-1, 1): h = s*float(d["R0"])*(1+spread(3)); x.plot([h, h], [0, 14], color=ACC, lw=2); x.text(h, 16, "paper", ha="center", fontsize=9, color="#C93F12")
    y = ax[2]; g = np.linspace(.6, 6.6, 200); y.plot(g, [spread(v) for v in g], color=ACC, lw=2.5, label="Published law, Staron and Hinch (2005)"); q = ("1", "3", "6"); y.plot([G["lammps"][k]["a"] for k in q], [G["lammps"][k]["spread"] for k in q], "o", color=MAIN, ms=9, label="LAMMPS, 8000 grains"); y.plot([G["chrono"][k]["a"] for k in q], [G["chrono"][k]["spread"] for k in q], "x", color=INK, ms=9, mew=2.2, label="Chrono, 4000 grains"); y.set_xlabel("Height / half width of the column at the start"); y.set_title("Distance the heap runs / half width", color=MUTED); y.legend(loc="upper left"); y.set_ylim(0, 13)
    for t in T:
        for n, d in D.items(): j = min(int(np.searchsorted(d["t"], t)), len(d["t"])-1); i = max(j-1, 0); w = 1. if j == i else float(np.clip((t-d["t"][i])/(d["t"][j]-d["t"][i]), 0, 1)); C[n].set_offsets(np.c_[d["x"][i]+w*(d["x"][j]-d["x"][i]), d["y"][i]+w*(d["y"][j]-d["y"][i])])
        film.add(fig, 12 if t == T[0] else 1)
        if abs(t-keep) < .28: fig.savefig(film.f+".png", dpi=150)
    film.add(fig, 30); film.close()


def own(case, tool, src, name):                             # videos that the script of the benchmark draws itself
    def go():
        import shutil
        d = f"{R}/benchmarks/{case}/media"; os.makedirs(d, exist_ok=True); w = f"{W}{case}/{tool}/{src}"
        if os.path.exists(w+".mp4"): shutil.copy(w+".mp4", f"{d}/{name}.mp4"); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", w+".mp4", "-vf", "fps=6,scale=420:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none", f"{d}/{name}.gif"], check=True)
        if os.path.exists(w+".png"): shutil.copy(w+".png", f"{d}/{name}.png")
        DONE.append(f"{d}/{name}")
    return go


def tri_grid(x, y, cells, X, Y, *vals):
    """values at the corner points of triangles on a regular grid"""
    from matplotlib.tri import LinearTriInterpolator as I, Triangulation as T
    t = T(x, y, cells[:, :3]); f = t.get_trifinder(); return [np.ma.filled(I(t, v, f)(X, Y), np.nan) for v in vals]


def mhd_duct():
    from scipy.interpolate import griddata
    D = np.load(W+"mhd_duct/fenicsx/fields.npz"); g = np.linspace(-1, 1, 161); X, Y = np.meshgrid(g, g); K = (("shercliff_20", "Weak field, no wall conducts"), ("shercliff_500", "Strong field, no wall conducts"), ("hunt_500", "Strong field, two walls conduct")); film = Film("mhd_duct", "metal")
    fig, ax = plt.subplots(2, 3, figsize=(11, 8.1), gridspec_kw=dict(hspace=.1, wspace=.08, left=.06, right=.985, top=.86, bottom=.02)); P = []; [(q.set_xticks([]), q.set_yticks([]), q.set_aspect("equal"), [z.set_visible(True) for z in q.spines.values()]) for q in ax.flat]
    for (k, t), (a, b) in zip(K, ax.T):
        d = D[k]; u = griddata(d[:, :2], d[:, 2], (abs(X), abs(Y))); a.imshow(np.nan_to_num(u/np.nanmax(u)), extent=(-1, 1, -1, 1), origin="lower", cmap=FLOW, vmin=0, vmax=1, interpolation="bilinear"); a.set_title(t, fontsize=12.5); a.set_xlim(-1, 1); a.set_ylim(-1, 1); c = d[np.isclose(d[:, 1], 0)]; c = c[np.argsort(c[:, 0])]
        if k[0] == "h": [a.axhline(y, color=ACC, lw=9) for y in (-1, 1)]
        x = np.tile(np.linspace(-.985, .985, 61), 8); z0 = np.repeat(np.arange(8)*.25, 61); v = np.interp(abs(x), c[:, 0], c[:, 2])/c[:, 2].max(); b.set_xlim(-1, 1); b.set_ylim(0, 2); P.append((b.scatter(x, z0, s=9, c=MAIN if k[0] == "s" else "#E9571F", lw=0), x, z0, v))
    ax[0, 0].annotate("", (0, .5), (0, -.5), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=3)); ax[0, 0].text(.08, 0, "magnetic field", fontsize=11, color="white", va="center"); fig.text(.06, .94, "Liquid metal in a duct, a magnetic field brakes it", fontsize=15); [fig.text(.03, y, t, rotation=90, fontsize=11, color=MUTED, va="center") for y, t in ((.65, "along the duct, dark = fast"), (.23, "from above, middle plane"))]
    for i in range(150):
        for q, x, z0, v in P: q.set_offsets(np.c_[x, (z0+v*i*.0125)%2])
        film.add(fig)
        if i == 30: fig.savefig(film.f+".png", dpi=150)
    film.close()


def piezo_bimorph():
    D = np.load(W+"piezo_bimorph/fenicsx/fields.npz"); x = D["x"]*1e3; r = J(W+"piezo_bimorph/fenicsx/piezo.json"); g = J(W+"piezo_bimorph/getfem/piezo.json"); film = Film("piezo_bimorph", "strip"); fig = plt.figure(figsize=(11, 5.4)); fig.text(.05, .91, "A strip that bends with voltage, and makes voltage when bent", fontsize=15); a, b = fig.add_axes([.05, .1, .44, .68]), fig.add_axes([.58, .13, .39, .65]); xs = np.unique(np.round(x[:, 0], 6)); A, S = (np.interp(xs, *(lambda m: (x[m, 0][np.argsort(x[m, 0])], D[k][m, 1][np.argsort(x[m, 0])]))(np.isclose(x[:, 1], .5))) for k in ("actuator", "sensor"))
    e = np.arange(5)*20+10; b.bar(e, r["volts_exact"], 19, color=ACC, alpha=.35, label="Theory"); b.plot(e, r["volts"], "o", mfc="none", mec=INK, ms=11, mew=1.6, label="FEniCSx"); b.plot(e, g["volts"], "x", color=MAIN, ms=8, mew=2, label="GetFEM"); b.set_ylim(0, 340); b.set_xlabel("Place along the strip, mm"); b.set_title("Tip lifted by 1 cm: volts on five electrodes", fontsize=12); b.legend(frameon=False)
    for i in range(100):
        v = np.sin(2*np.pi*i/50); a.cla(); y = A/A[-1]*v*3.44; a.fill_between(xs, y, y+.55, color="#C93F12" if v > 0 else MAIN, alpha=.25+.75*abs(v), lw=0); a.fill_between(xs, y-.55, y, color=MAIN if v > 0 else "#C93F12", alpha=.25+.75*abs(v), lw=0); a.plot(xs, y, color=INK, lw=1); a.fill_between([-4, 0], -2.2, 2.2, color="#8A9BA1"); a.set_xlim(-4, 104); a.set_ylim(-4.8, 4.8); a.set_xlabel("mm"); a.set_yticks([-3.44, 0, 3.44]); a.set_yticklabels(["-0.34", "0", "0.34"]); a.set_title(f"Voltage {v:+.2f} V: tip at {.344*v:+.2f} thousandths of a mm", fontsize=12); film.add(fig)
        if i == 12: fig.savefig(film.f+".png", dpi=150)
    film.close()


def microwave_food():
    D = np.load(W+"microwave_food/fenicsx/fields.npz"); sys.path.insert(0, R+"/benchmarks/microwave_food"); import micro as ex; film = Film("microwave_food", "microwave"); fig, ax = plt.subplots(2, 3, figsize=(11, 7.4), gridspec_kw=dict(left=.03, right=.98, top=.84, bottom=.03, hspace=.12, wspace=.08)); I = []; fig.text(.03, .94, "A microwave runs into a roll of moist food", fontsize=15); fig.text(.03, .895, "Top: the wave. Bottom: heating, each compared with its hottest spot", fontsize=11, color=MUTED)
    for (k, a), (p, q) in zip(ex.RADII.items(), ax.T):
        x, t, E = D[k+"_x"], D[k+"_t"], D[k+"_E"]/ex.E0; h = .085; g = np.linspace(-h, h, 260); X, Y = np.meshgrid(g, g); re, im = tri_grid(*x.T, t, X, Y, E.real, E.imag); I.append((p.imshow(re, extent=(-h, h, -h, h), origin="lower", cmap=WAVE, vmin=-1.6, vmax=1.6, interpolation="bilinear"), re, im)); c = np.linspace(0, 2*np.pi, 200); p.plot(a*np.cos(c), a*np.sin(c), color=INK, lw=1.3); p.set_title(f"{2000*a:.0f} mm thick", fontsize=12)
        G = np.linspace(-a, a, 300); X, Y = np.meshgrid(G, G); re, im = tri_grid(*x.T, t, X, Y, E.real, E.imag); w = np.where(np.hypot(X, Y) <= a*.995, re**2+im**2, np.nan); q.imshow(w/np.nanmax(w), extent=(-a, a, -a, a), origin="lower", cmap=HEAT, vmin=0, vmax=1); q.set_xlim(-a*1.02, a*1.02); q.set_ylim(-a*1.02, a*1.02); q.plot(a*np.cos(c), a*np.sin(c), color=INK, lw=1.3); [(z.set_aspect("equal"), z.axis("off")) for z in (p, q)]
    for i in range(120):
        w = np.exp(2j*np.pi*i/40)
        for o, re, im in I: o.set_data(re*w.real-im*w.imag)
        film.add(fig)
    film.close(fig)


def drop_electric_field():
    from scipy.interpolate import LinearNDInterpolator
    sys.path.insert(0, R+"/benchmarks/drop_electric_field"); import drop as ex; D = np.load(W+"drop_electric_field/fenicsx/fields.npz"); x = D["x"]; film = Film("drop_electric_field", "drop"); fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), gridspec_kw=dict(left=.02, right=.98, top=.82, bottom=.03, wspace=.04)); near = np.hypot(*x.T) < 4; rng = np.random.default_rng(4); Q = []; fig.text(.02, .93, "A drop in an electric field starts to turn", fontsize=15)
    for a, k, t, Ca in zip(ax, ("flat", "long"), ("Conducts badly: flat", "Conducts well: long"), (.25, .4)):
        u = LinearNDInterpolator(x[near], D[k+"_u"][near]); f = LinearNDInterpolator(x[near], D[k+"_phi"][near]); s = ex.shape(*ex.CASES[k])*Ca*4/3; th = np.linspace(0, 2*np.pi, 300); rad = lambda c: 1+s*(3*c*c-1)/2; g = np.linspace(0, 2.6, 130); X, Y = np.meshgrid(np.linspace(-2.6, 2.6, 260), np.linspace(-1.9, 1.9, 190)); P = f(abs(X), abs(Y))*np.sign(Y); a.contour(X, Y, P, levels=np.linspace(-2.4, 2.4, 25), colors="#FFB38A", linewidths=.9, linestyles="solid"); a.fill(rad(np.cos(th))*np.sin(th), rad(np.cos(th))*np.cos(th), color=FLOW(.35), alpha=.75, lw=0); a.plot(rad(np.cos(th))*np.sin(th), rad(np.cos(th))*np.cos(th), color=INK, lw=1.5)
        z = np.c_[rng.uniform(-2.5, 2.5, 900), rng.uniform(-1.8, 1.8, 900)]; a.set_xlim(-2.5, 2.5); a.set_ylim(-1.8, 1.8); a.set_aspect("equal"); a.axis("off"); a.set_title(t, fontsize=13); top = abs(ex.surface(*ex.CASES[k])); Q.append([a.scatter(*z.T, s=7, color=INK, lw=0), z, u, 1/top, s]); [a.text(0, y, c, ha="center", va="center", fontsize=13, color="#C93F12") for y, c in ((1.72, "+  +  +  +  +  +  +  +"), (-1.72, "–  –  –  –  –  –  –  –"))]
    def step(z, u, v, s):
        d = np.maximum(np.hypot(*z.T), 1e-9); q = z/(1+s*(3*(z[:, 1]/d)**2-1)/2*np.minimum(1, 1/d)**2)[:, None]; w = u(np.abs(q)); w = np.nan_to_num(w)*np.where(q < 0, -1, 1); return z+w*v*.012
    for i in range(200):
        for q in Q:
            q[1] = step(q[1], q[2], q[3], q[4]); o = (abs(q[1][:, 0]) > 2.5)|(abs(q[1][:, 1]) > 1.8); q[1][o] = np.c_[rng.uniform(-2.5, 2.5, o.sum()), rng.uniform(-1.8, 1.8, o.sum())]; q[0].set_offsets(q[1])
        film.add(fig)
    film.close(fig)


def ringing_beam():
    D = np.load(W+"ringing_beam/fenicsx/fields.npz"); sys.path.insert(0, R+"/benchmarks/ringing_beam"); import ring as ex; f, g = (J(f"{W}ringing_beam/{t}/ring.json") for t in ("fenicsx", "getfem")); x, u, T = D["x"], D["u"], D["T"]; xs, ys = np.unique(np.round(x[:, 0], 6)), np.unique(np.round(x[:, 1], 6)); o = np.lexsort((np.round(x[:, 0], 6), np.round(x[:, 1], 6))); X, Y = (x[o, i].reshape(len(ys), len(xs)) for i in (0, 1)); r = np.exp(-1j*np.angle(u[np.argmax(abs(u[:, 1])), 1])); U, T = u[o, 1].reshape(X.shape)*r, T[o].reshape(X.shape)*r; U, m = U/abs(U).max(), abs(T).max(); film = Film("ringing_beam", "ring")
    fig = plt.figure(figsize=(11, 6.4)); a, b = fig.add_axes([.04, .5, .93, .33]), fig.add_axes([.1, .1, .84, .27]); fig.text(.04, .92, "A tiny beam rings, warm where it is squeezed, cool where it is stretched", fontsize=15); xx = np.geomspace(.4, 16, 200); th = np.array([ex.thickness(q) for q in xx]); b.semilogx(th*1e6, [ex.loss(t, ex.omega(t))*1e5 for t in th], color=ACC, lw=8, alpha=.35, label="Theory"); b.plot([q["thickness"]*1e6 for q in f], [q["loss"]*1e5 for q in f], "o", mfc="none", mec=INK, ms=11, mew=1.6, label="FEniCSx"); b.plot([q["thickness"]*1e6 for q in g], [q["loss"]*1e5 for q in g], "x", color=MAIN, ms=8, mew=2, label="GetFEM"); b.set_xlabel("Thickness of the beam, micrometres"); b.set_title("Loss factor 1/Q, in 1/100000", fontsize=12); b.legend(frameon=False); b.set_ylim(0, 11); b.set_xticks([1, 10, 100, 1000]); b.set_xticklabels(["1", "10", "100", "1000"])
    for i in range(100):
        w = np.exp(2j*np.pi*i/50); a.cla(); a.pcolormesh(X, Y*1.6+4*(U*w).real, (T*w).real/m, cmap=WAVE, vmin=-1, vmax=1, shading="gouraud"); a.set_xlim(-1.2, 51.2); a.set_ylim(-4.6, 6.2); a.axis("off"); [a.fill_between(q, -1.2, 2.8, color="#8A9BA1", lw=0) for q in ((-1.2, 0), (50, 51.2))]; film.add(fig)
        if i == 2: fig.savefig(film.f+".png", dpi=150)
    film.close()


def benard_marangoni():
    from scipy.interpolate import LinearNDInterpolator as I
    D = np.load(W+"benard_marangoni/fenicsx/fields.npz"); x, (u, w, T) = D["x_0"], D["f_0"]; L = x[:, 0].max(); T = T*np.sign(T[np.argmax(abs(T)*(x[:, 0] < 1e-6))]); s = np.sign(w[np.argmax(abs(w)*(x[:, 0] < 1e-6))]); u, w = u*s, w*s; v = I(x, np.c_[u, w]/np.hypot(u, w).max()); t = I(x, T/abs(T).max()); fold = lambda X: (lambda q: (np.where(q > L, 2*L-q, q), np.where(q > L, -1, 1)))(np.mod(X, 2*L))
    film = Film("benard_marangoni", "cells"); fig = plt.figure(figsize=(11, 5.6)); a, b = fig.add_axes([.03, .1, .5, .68]), fig.add_axes([.58, .06, .39, .76]); fig.text(.03, .91, "Cells in a thin heated oil layer", fontsize=15); g = np.linspace(0, 2*L, 300); Y = np.linspace(0, 1, 90); X, Z = np.meshgrid(g, Y); a.imshow(1-Z+.28*np.nan_to_num(t(fold(X)[0], Z)), extent=(0, 2*L, 0, 1), origin="lower", cmap=HEAT, vmin=-.1, vmax=1.15, aspect="equal"); a.set_xticks([]); a.set_yticks([]); a.set_title("From the side: warm oil rises, the surface pulls it aside", fontsize=12); k = np.pi/L; h = np.linspace(-6.2, 6.2, 420); X, Y = np.meshgrid(h, h); H = sum(np.cos(k*(X*np.cos(q)+Y*np.sin(q))) for q in (0, 2*np.pi/3, 4*np.pi/3))
    b.imshow(H, cmap=HEAT, vmin=-1.5, vmax=3); b.axis("off"); b.set_title("From above: three such waves make a honeycomb", fontsize=12); rng = np.random.default_rng(3); z = np.c_[rng.uniform(0, 2*L, 420), rng.uniform(.02, .98, 420)]; q = a.scatter(*z.T, s=13, c=INK, lw=0); a.set_xlim(0, 2*L); a.set_ylim(0, 1)
    for i in range(160):
        for _ in range(2): f, sg = fold(z[:, 0]); d = np.nan_to_num(v(f, z[:, 1])); z = np.clip(z+d*np.c_[sg, np.ones(len(sg))]*.012, [0, .002], [2*L, .998])
        q.set_offsets(z); film.add(fig)
    film.close(fig)


def convection_magnetic():
    from scipy.interpolate import RegularGridInterpolator as RI
    w = W+"convection_magnetic/openfoam/"; film = Film("convection_magnetic", "magnet"); fig, ax = plt.subplots(1, 3, figsize=(11, 5), gridspec_kw=dict(left=.03, right=.98, top=.72, bottom=.04, wspace=.08)); fig.text(.03, .92, "Liquid metal turns between a hot and a cold wall, in a magnetic field", fontsize=15); rng = np.random.default_rng(5); Q = []; o = J(w+"cube.json")
    def field(f, k): t = open(f).read(); i = t.index("internalField"); a = t.index("(", i); v = np.array(re.findall(r"[-+]?[\d.]+(?:e[-+]?\d+)?", t[a:t.index(";", a)]), float); n = round((len(v)/k)**(1/3)); return v.reshape(n, n, n, k)
    for a, f, t in zip(ax, "xzy", ("Field from hot to cold", "Field upwards", "Field along the swirl")):
        d = f"{w}field_{f}/"; T = max((g for g in os.listdir(d) if re.fullmatch(r"[\d.]+", g) and g != "0"), key=float); U, C = field(f"{d}{T}/U", 3), field(f"{d}{T}/T", 1)[..., 0]; n = len(U); r = float(re.search(r"\(\.5 \.5 ([\d.]+)\)", open(d+"system/blockMeshDict").read())[1])**(1/(n//2-1)); h = r**np.arange(n//2); h = np.r_[h, h[::-1]]/h.sum()/2; c = np.r_[0, np.cumsum(h)-h/2, 1]; pad = lambda z, l, q: np.pad(z, 1, mode="edge") if l is None else np.pad(z, 1); m = n//2; u, v = (pad(U[:, m-1:m+1, :, i].mean(1), 0, 0) for i in (0, 2)); K = pad(C[:, m-1:m+1].mean(1), None, 0); K[:, 0], K[:, -1] = 1, 0; V = RI((c, c), np.stack([u, v], -1)); g = np.linspace(0, 1, 260); X, Y = np.meshgrid(g, g); a.imshow(RI((c, c), K)((Y, X)), extent=(0, 1, 0, 1), origin="lower", cmap=WAVE, vmin=0, vmax=1, interpolation="bilinear"); a.set_title(f"{t}\nheat flow {o[f]['nusselt']:.2f} times conduction", fontsize=12); a.set_xticks([]); a.set_yticks([]); z = rng.uniform(.01, .99, (450, 2)); Q.append([a.scatter(*z.T, s=9, c=INK, lw=0), z, V]); a.set_xlim(0, 1); a.set_ylim(0, 1)
    ax[0].annotate("", (.75, .5), (.25, .5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5)); ax[1].annotate("", (.5, .75), (.5, .25), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5)); ax[2].plot(.5, .5, "o", mfc="none", mec=INK, ms=17, mew=2.5); ax[2].plot(.5, .5, "o", c=INK, ms=6)
    for i in range(180):
        for q in Q:
            for _ in range(2): q[1] = np.clip(q[1]+.018*q[2](q[1][:, ::-1]), .001, .999)
            q[0].set_offsets(q[1])
        film.add(fig)
    film.close(fig)


def stretched_sheet():
    from matplotlib.colors import LightSource; from scipy.interpolate import RegularGridInterpolator as RGI; w_ = W+"stretched_sheet/"; d = np.load(w_+"fenicsx/fields.npz"); f, g = (J(f"{w_}{t}/sheet.json") for t in ("fenicsx", "getfem")); D = {}
    for l in csv.reader(q for q in open(R+"/benchmarks/stretched_sheet/data/panaitescu2019.csv") if q[0] != "#"): D.setdefault((l[0], l[1]), []).append((l[2], l[3]))
    D = {k: np.array(v, float) for k, v in D.items() if k[0] != "who"}; X = d["x"]; ax, ay = np.unique(X[:, 0].round(9)), np.unique(X[:, 1].round(9)); o = np.lexsort((X[:, 1].round(9), X[:, 0].round(9))); e = d["strain"]; k = e.argsort(); e = np.r_[0, e[k]]; G = {a: np.concatenate([np.zeros((1, len(ax), len(ay))), d[a][k][:, o].reshape(-1, len(ax), len(ay))]) for a in "uvw"}; gx, gy = np.linspace(0, 1, 121), np.linspace(0, .5, 121); mx, my = np.meshgrid(gx, gy, indexing="ij"); P = np.stack([mx, my], -1); film = Film("stretched_sheet", "sheet", fps=20); fig = plt.figure(figsize=(12, 6.6)); fig.text(.02, .94, "Pull a rubber sheet, and it wrinkles. Pull harder, and it is flat again", fontsize=15); a = fig.add_axes([0, .02, .62, .9]); b = fig.add_axes([.7, .13, .27, .68]); ls = LightSource(azdeg=90, altdeg=38)
    for s in np.r_[np.linspace(0, .46, 170), np.full(16, .46)]:
        i = int(np.clip(np.searchsorted(e, s)-1, 0, len(e)-2)); c = min(1, (s-e[i])/(e[i+1]-e[i])); U = {q: RGI((ax, ay), (1-c)*G[q][i]+c*G[q][i+1])(P) for q in "uvw"}; x, y, z = mx+U["u"], my+U["v"], U["w"]*1e3; top = lambda q, m: np.concatenate([m*q[:, :0:-1], q], 1); full = lambda q, mx_, my_: np.concatenate([mx_*top(q, my_)[:0:-1], top(q, my_)], 0); x, y, z = full(x, -1, 1), full(y, 1, -1), full(z, 1, -1); sl = np.gradient(z, axis=1)/np.gradient(y, axis=1); sh = np.clip(.5+sl/330, 0, 1)
        a.clear(); a.pcolormesh(y, x, sh, cmap=LSC.from_list("latex", ["#7C3A1E", "#D98A5B", "#F6D3BC", "#FFF6EF"]), vmin=0, vmax=1, shading="gouraud", rasterized=True); [a.fill_between([-.56, .56], q*(1+s), q*(1.09+s), color="#5E6E74", lw=0) for q in (-1, 1)]; [a.annotate("", (0, q*(1.27+s)), (0, q*(1.1+s)), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=3)) for q in (-1, 1)]; a.set_xlim(-1.35, 1.35); a.set_ylim(-1.8, 1.8); a.set_aspect("equal"); a.axis("off"); a.text(.72, 0, f"stretched\nby {100*s:.0f} %", fontsize=13)
        b.clear(); m = D["measured", "height"]; q = D["calculated", "height"]; b.plot(100*q[:, 0], q[:, 1], color="#B9CDD1", lw=6, label="Their calculation (Abaqus)"); C = np.array(f["curve"]); h = np.interp(np.linspace(0, .46, 300), C[:, 0], C[:, 1], left=0); t = np.linspace(0, .46, 300); b.plot(100*t[t <= s], h[t <= s], color=MAIN, lw=2.6, label="FEniCSx"); C = np.array(g["curve"]); v = C[:, 0] <= s; b.plot(100*C[v, 0], C[v, 1], "o", mfc="none", color=MAIN, ms=7, label="GetFEM"); b.plot(100*m[:, 0], m[:, 1], "o", color=ACC, ms=5, label="Measured (Panaitescu and others 2019)"); b.set_xlim(0, 47); b.set_ylim(0, 4.6); b.set_xlabel("Stretch (%)"); b.set_title("Height of the wrinkles / thickness of the sheet", fontsize=10.5); b.legend(frameon=False, fontsize=8.5, loc="upper right"); [b.spines[z_].set_visible(False) for z_ in ("top", "right")]; film.add(fig)
    film.close(fig)

def peristalsis():
    from scipy.interpolate import RegularGridInterpolator as RGI; w_ = W+"peristalsis/"; d = np.load(w_+"fenicsx/fields.npz"); f, g = (J(f"{w_}{t}/wave.json") for t in ("fenicsx", "getfem")); xv = d["xv"]; ax, ay = np.unique(np.round(xv[:, 0], 9)), np.unique(np.round(xv[:, 1], 9)); o = np.lexsort((np.round(xv[:, 1], 9), np.round(xv[:, 0], 9))); L = 4.; film = Film("peristalsis", "wave", fps=20); fig = plt.figure(figsize=(12, 6.4)); fig.text(.02, .94, "Waves of the wall push fluid along. Only strong waves carry it with them", fontsize=15); A = [fig.add_axes([.01, y, .61, .36]) for y in (.5, .06)]; b = fig.add_axes([.7, .13, .27, .68]); rng = np.random.default_rng(2); N = 1500; T = [fig.text(.02, y, "", fontsize=11) for y in (.875, .435)]
    S = []
    for c in (.2, .6):
        U = d[f"u0_4_{c}"][o].reshape(len(ax), len(ay), 2).astype(float); F = RGI((ax, ay), U, bounds_error=False, fill_value=None); X = rng.uniform(-6, 12, N); h = 1+c*np.cos(2*np.pi*X/L); S.append([c, F, X, rng.uniform(-1, 1, N)*h, np.floor(X/1.5).astype(int) % 4])
    C4 = np.array(["#0B6E7F", "#FF7A3D", "#0C2730", "#8FD0D8"]); dt = .02; q = np.linspace(0, 1, 80); s = lambda t: t
    for k in range(200):
        t = k*.06
        for a, st, tx in zip(A, S, T):
            c, F, X, Y, col = st
            def v(X, Y, t): z = (X-t+L/2) % L-L/2; h = 1+c*np.cos(2*np.pi*z/L); u = F(np.c_[z/L, np.minimum(abs(Y)/h, 1)]); return u[:, 0]+1, u[:, 1]*np.sign(Y)
            if k:
                for _ in range(3): u, w = v(X, Y, t-.06+_*dt); u, w = v(X+dt/2*u, Y+dt/2*w, t-.06+(_+.5)*dt); X = X+dt*u; Y = Y+dt*w
                h = 1+c*np.cos(2*np.pi*(X-t)/L); Y = np.clip(Y, -h*.999, h*.999); st[2], st[3] = X, Y
            a.clear(); x = np.linspace(0, 12, 400); h = 1+c*np.cos(2*np.pi*(x-t)/L); a.fill_between(x, -h, h, color="#EEF5F6", lw=0); a.scatter(X, Y, s=11, c=C4[col], lw=0); [a.fill_between(x, sg*h, sg*1.85, color="#F2C4AE", lw=0) for sg in (-1, 1)]; [a.plot(x, sg*h, color="#C9603A", lw=2.5) for sg in (-1, 1)]; a.set_xlim(0, 12); a.set_ylim(-1.7, 1.7); a.set_aspect("equal"); a.axis("off"); tx.set_text(f"Amplitude {c} of the radius: the fluid goes {f['cases'][f'0_4_{c}']['flow']/np.pi/(1+c*c/2)*100:.0f} % as fast as the wave")
        if k == 0:
            z = np.linspace(0, .999, 100); lw = []
            for c in z: h = 1+c*np.cos(2*np.pi*(np.arange(2000)+.5)/2000); lw.append(-np.pi*np.mean(h**-2)/np.mean(h**-4)+np.pi*(1+c*c/2))
            b.plot(z, lw, color="#B9CDD1", lw=6, label="Exact, very long waves"); X4 = (.2, .4, .6, .8); D = {(a_, int(b_), int(c_), float(e_)): float(v_) for a_, b_, c_, e_, v_ in (l.strip().split(",") for l in open(R+"/benchmarks/peristalsis/data/josipovic2026.csv") if l[0] not in "#k")}
            for l_, col, n in ((1, ACC, "Wave as long as the radius"), (2, MAIN, "Twice as long")): b.plot(X4, [f["cases"][f"0_{l_}_{c}"]["flow"] for c in X4], color=col, lw=2.2, label=n+", FEniCSx"); b.plot(X4, [g["cases"][f"0_{l_}_{c}"]["flow"] for c in X4], "o", mfc="none", color=col, ms=9, label="GetFEM"); b.plot(X4, [D["flow", 0, l_, c] for c in X4], "o", color=INK, ms=4, label="Josipovic and others 2026" if l_ == 2 else None)
            b.set_xlim(0, 1); b.set_ylim(0, 5); b.set_xlabel("Amplitude of the wave / radius"); b.set_title("Flow / (speed of the wave x radius²)", fontsize=10.5); b.legend(frameon=False, fontsize=8.5, loc="upper left"); [b.spines[z].set_visible(False) for z in ("top", "right")]
        film.add(fig)
    film.close(fig)

def squeeze_flow():
    f, g = (J(W+f"squeeze_flow/{t}/squeeze.json")["cases"] for t in ("fenicsx", "getfem")); VOL = dict(I=.204e-6, VI=.575e-6); film = Film("squeeze_flow", "squeeze", fps=20); fig = plt.figure(figsize=(12, 6.6)); fig.text(.02, .94, "Press a drop between two plates: fast at first, then ever more slowly", fontsize=15); S = {"I": (fig.add_axes([.02, .3, .25, .52]), fig.add_axes([.02, .1, .25, .16]), "Glycerol, 2.9 N", MAIN), "VI": (fig.add_axes([.28, .3, .25, .52]), fig.add_axes([.28, .1, .25, .16]), "PVP solution, 8.6 N", ACC)}; b = fig.add_axes([.61, .13, .36, .7]); tt = np.geomspace(.07, 230, 170)
    for t in np.r_[np.full(8, tt[0]), tt, np.full(20, tt[-1])]:
        b.clear()
        for c, (a, s, n, col) in S.items():
            q, z = f[c], g[c]; r = lambda x: 100*np.exp(np.interp(np.log(x), np.log(np.array(q["t"][1:])), np.log(q["r"][1:]))); e, h = r(t), 1e5*0; h = VOL[c]/(np.pi*(e/100)**2)*1e3; m = 100*np.exp(np.interp(np.log(t), np.log(q["tm"]), np.log(q["rm"]))); w = np.linspace(0, 2*np.pi, 181)
            a.clear(); a.fill(e*np.cos(w), e*np.sin(w), color=col, alpha=.85, lw=0); a.plot(m*np.cos(w), m*np.sin(w), color=INK, lw=2, ls=(0, (4, 3))); a.set_xlim(-3.7, 3.7); a.set_ylim(-3.7, 3.7); a.set_aspect("equal"); a.axis("off"); a.set_title(n, fontsize=11)
            s.clear(); s.fill_between([-e, e], -h/2, h/2, color=col, alpha=.85, lw=0); [s.fill_between([-3.6, 3.6], k*h/2, k*(h/2+.12), color="#8FA0A6", lw=0) for k in (-1, 1)]; s.set_xlim(-3.7, 3.7); s.set_ylim(-.95, .95); s.axis("off"); s.text(0, -.93, f"gap {h:.2f} mm", ha="center", fontsize=10, va="bottom")
            k = np.array(q["t"]) <= t; b.semilogx(np.array(q["t"])[k][1:], 100*np.array(q["r"])[k][1:], color=col, lw=2.6, label=n+", FEniCSx"); k = np.array(z["t"]) <= t; b.semilogx(np.array(z["t"])[k][1::7], 100*np.array(z["r"])[k][1::7], "o", mfc="none", color=col, ms=7, label="GetFEM"); b.semilogx(q["tm"], 100*np.array(q["rm"]), "o", color=INK, ms=4, label="Measured (Rinkens and others 2023)" if c == "VI" else None)
        b.set_xlim(.05, 400); b.set_ylim(1, 4); b.set_xticks([.1, 1, 10, 100]); b.set_xticklabels(["0.1", "1", "10", "100"]); b.set_xlabel("Seconds"); b.set_title("Radius (cm)", fontsize=10.5); b.legend(frameon=False, fontsize=9, loc="upper left"); [b.spines[z].set_visible(False) for z in ("top", "right")]; txt = fig.text(.02, .87, f"after {t:.2f} s" if t < 10 else f"after {t:.0f} s", fontsize=12); film.add(fig); txt.remove()
    film.close(fig)

def lid_cavity():                                             # the steady flow, with dye that is carried around
    from scipy.interpolate import RegularGridInterpolator as RGI; w_ = W+"lid_cavity/"; d = np.load(w_+"fenicsx/fields.npz"); f, o = (J(f"{w_}{t}/cavity.json") for t in ("fenicsx", "openfoam")); P = list(csv.reader(l for l in open(R+"/benchmarks/lid_cavity/data/erturk2005.csv") if l[0] != "#")); film = Film("lid_cavity", "cavity", fps=20); fig = plt.figure(figsize=(12, 6.8)); head = fig.text(.02, .94, "", fontsize=15); a = fig.add_axes([.02, .03, .5, .88]); b = fig.add_axes([.62, .13, .34, .7]); X, Y = d["x"], d["y"]; g = np.random.default_rng(3); q = g.random((1500, 2)); hue = np.where(q[:, 1] > .75, 2, np.where(q[:, 1] > .5, 1, np.where(q[:, 1] > .25, 3, 0))); C4 = np.array(["#0B6E7F", "#FF7A3D", "#0C2730", "#8FD0D8"])[hue]
    for Re, n in ((1000, 50), (5000, 50), (20000, 60)):
        U = RGI((X, Y), d[f"u{Re}"].astype(float), bounds_error=False, fill_value=None); p = q.copy(); psi = d[f"psi{Re}"]; k = P[0].index(f"Re{Re}")
        for i in range(n):
            for _ in range(8): v = U(p); m = U(np.clip(p+.0125*v, 0, 1)); p = np.clip(p+.025*m, 0, 1)
            a.clear(); a.scatter(*p.T, s=42, c=C4, lw=0); a.contour(X, Y, psi.T, levels=[1e-5, 5e-4, 1.5e-3, 2.5e-3], colors="#C93F12", linewidths=1); a.plot([0, 0, 1, 1], [1, 0, 0, 1], color=INK, lw=3); a.annotate("", (.75, 1.035), (.25, 1.035), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=2.5)); a.set_xlim(-.01, 1.01); a.set_ylim(-.01, 1.06); a.set_aspect("equal"); a.axis("off"); head.set_text(f"A box with a sliding lid, Reynolds number {Re}")
            if i == 0:
                b.clear(); c = f[str(Re)]; b.plot(c["u"], c["xu"], color=MAIN, lw=2.4, label="FEniCSx"); z = o.get(str(Re)); z and b.plot(z["u"], z["xu"], color="#8FD0D8", lw=2, ls="--", label="OpenFOAM"); u = np.array([[float(r[1]), float(r[k])] for r in P[1:] if r[0] == "u"]); b.plot(u[:, 1], u[:, 0], "o", color=ACC, ms=5, label="Erturk and others 2005"); b.set_xlabel("Speed along the lid"); b.set_title("Height on the middle line", fontsize=10.5); b.legend(frameon=False, fontsize=9, loc="center right"); [b.spines[s].set_visible(False) for s in ("top", "right")]
            film.add(fig)
    film.close(fig)

def silo_mankoc2007():
    from matplotlib.collections import EllipseCollection as EC; w_ = W+"silo_mankoc2007/"; d = np.load(w_+"lammps/fields_14.50.npz"); l, c = (J(f"{w_}{t}/silo.json") for t in ("lammps", "chrono")); M = np.array([[float(v) for v in q.split(",")] for q in open(R+"/benchmarks/silo_mankoc2007/data/mankoc2007.csv") if q[0] not in "#o"]); T, Q = d["t"], d["q"].astype(float); D = 14.5; band = ((Q[0, :, 1]-Q[0, :, 1].min())//9).astype(int); C5 = np.array([matplotlib.colors.to_rgb(k) for k in ("#0B6E7F", "#F4F7F7", "#FF7A3D", "#8FD0D8", "#FFD9C2")])[band % 5]; film = Film("silo_mankoc2007", "silo", fps=20); fig = plt.figure(figsize=(12, 6.8), facecolor=INK); fig.text(.02, .94, "A silo empties at a steady rate", fontsize=15, color="w"); a = fig.add_axes([.02, .03, .52, .88]); b = fig.add_axes([.64, .57, .33, .29], facecolor=INK); e = fig.add_axes([.64, .11, .33, .31], facecolor=INK); r = l["14.50"]; rt, ro = np.array(r["t"])*.0101, np.array(r["out"])
    for i in np.r_[np.zeros(8, int), np.arange(len(T)), np.full(16, len(T)-1)]:
        a.clear(); P = Q[i]; o = np.isfinite(P[:, 0]) & (P[:, 1] > -11.5); a.add_collection(EC(np.ones(o.sum()), np.ones(o.sum()), np.zeros(o.sum()), units="x", offsets=P[o, :2], transOffset=a.transData, facecolors=C5[o], edgecolors="none")); [a.plot(x, y, color="#C9D6DA", lw=3) for x, y in (([-50.6, -50.6, -D/2], [98, -.3, -.3]), ([50.6, 50.6, D/2], [98, -.3, -.3]))]; a.set_xlim(-53, 53); a.set_ylim(-12, 100); a.set_aspect("equal"); a.axis("off"); s = T[i]*.0101
        b.clear(); k = rt <= s+1e-9; b.plot(rt[k], ro[k], color="#8FD0D8", lw=2.6, label="Beads that fell out (LAMMPS)"); x = np.linspace(0, rt[-1], 5); b.plot(x, x*r["measured"], color=ACC, ls="--", lw=1.6, label="Measured rate"); b.set_xlim(0, rt[-1]); b.set_ylim(0, ro[-1]*1.1); b.set_xlabel("Seconds", color="w"); b.set_title("Beads that fell out", fontsize=10.5, color="w"); b.legend(frameon=False, fontsize=9, labelcolor="w", loc="upper left")
        e.clear(); e.loglog(M[:, 0], M[:, 1], "o", color=ACC, ms=5, label="Measured (Mankoc and others 2007)"); e.loglog([float(q) for q in l], [q["flow"] for q in l.values()], "o", mfc="none", color="#8FD0D8", ms=11, mew=2, label="LAMMPS"); e.loglog([float(q) for q in c], [q["flow"] for q in c.values()], "x", color="w", ms=8, mew=2, label="Chrono"); e.set_xlabel("Opening / bead", color="w"); e.set_title("Beads per second", fontsize=10.5, color="w"); e.legend(frameon=False, fontsize=9, labelcolor="w", loc="lower right"); e.set_xticks([2, 5, 10, 20]); e.set_xticklabels(["2", "5", "10", "20"]); e.minorticks_off()
        for x in (b, e): x.tick_params(colors="w"); [x.spines[z].set_visible(False) for z in ("top", "right")]; [x.spines[z].set_color("#4d7480") for z in ("left", "bottom")]
        film.add(fig)
    film.close(fig)

def soap_film():
    w_ = W+"soap_film/"; d = np.load(w_+"fenicsx/fields.npz"); f, g = (J(f"{w_}{t}/film.json") for t in ("fenicsx", "getfem")); M = np.array([[float(v) for v in l] for l in csv.reader(q for q in open(R+"/benchmarks/soap_film/data/ito2010.csv") if q[0] not in "#d")]); film = Film("soap_film", "film", fps=20); fig = plt.figure(figsize=(12, 6.2)); head = fig.text(.02, .94, "", fontsize=15); a = fig.add_axes([-.06, -.12, .64, 1.1], projection="3d", computed_zorder=False); b = fig.add_axes([.62, .14, .35, .62]); H, A = np.array(d["h"]), np.array(d["a"]); top = H.argmax(); light = LSC.from_list("soap", ["#0B6E7F", "#5FB0BC", "#D9EEF0", "#FFFFFF", "#FFD9C2", "#FF9C66"]); T = np.linspace(0, 2*np.pi, 97); Tc = (T[1:]+T[:-1])/2
    def shade(X, Y, Z): p = np.stack([X, Y, Z], -1); n = np.cross(p[1:, :-1]-p[:-1, :-1], p[:-1, 1:]-p[:-1, :-1]); n /= np.linalg.norm(n, axis=-1, keepdims=True)+1e-12; c = light(.5+.5*np.sin(2.2*(n@np.array([.5, -.3, .8]))+1.1*p[:-1, :-1, 2])); c[..., 3] = .72; return c
    def look(yaw): a.clear(); a.set_axis_off(); a.set_xlim(-.85, .85); a.set_ylim(-.85, .85); a.set_zlim(-.68, .68); a.set_box_aspect((1, 1, .8)); a.view_init(17, yaw)
    seq = np.r_[np.linspace(.12, H[top], 110), np.full(16, H[top])]
    for i, h in enumerate(seq):
        o = np.arange(top+1); r = np.array([np.interp(h, H[o], d["r"][o, j]) for j in range(d["r"].shape[1])]); s = np.r_[-d["s"][::-1], d["s"][1:]]*h/2; r = np.r_[r[::-1], r[1:]]; look(-60+i*.25); X, Y, Z = r[:, None]*np.cos(T), r[:, None]*np.sin(T), np.repeat(s[:, None], len(T), 1); a.plot_surface(X, Y, Z, facecolors=shade(X, Y, Z), rcount=200, ccount=100, linewidth=0, antialiased=False, shade=False); [a.plot(np.cos(T), np.sin(T), z, color=INK, lw=4) for z in (-h/2, h/2)]
        head.set_text("Pull two rings apart: the soap film gets a waist, then it bursts"); b.clear(); e = np.linspace(.02, 1, 400); D = 2*e*np.arccosh(1/e); k = e >= f["neck_exact"]; b.plot(D[k], e[k], color="#B9CDD1", lw=6, label="Exact"); b.plot(D[~k], e[~k], color="#B9CDD1", lw=2, ls="--", label="Exact, but does not last"); b.plot(H[:top+1][H[:top+1] <= h], A[:top+1][H[:top+1] <= h], color=MAIN, lw=2.4, label="FEniCSx"); hg, ag = np.array(g["curve"]["h"]), np.array(g["curve"]["a"]); q = (ag >= f["neck_exact"]) & (hg <= h); b.plot(hg[q][::2], ag[q][::2], "o", mfc="none", color=MAIN, ms=6, label="GetFEM"); b.plot(M[:, 0], M[:, 1], "o", color=ACC, ms=5.5, label="Measured (Ito and Sato 2010)"); b.axvline(f["burst_exact"], color=INK, lw=1, ls=":"); b.set_xlim(0, 1.45); b.set_ylim(0, 1.08); b.set_xlabel("Distance of the rings / radius"); b.set_title("Width of the waist / radius", fontsize=10.5); b.legend(frameon=False, fontsize=9, loc="lower left"); [b.spines[z].set_visible(False) for z in ("top", "right")]
        if i >= 110: b.text(1.30, .3, "bursts", color=ACC, fontsize=12, ha="right")
        film.add(fig)
    from matplotlib.tri import Triangulation as Tr, LinearTriInterpolator as LI; x = np.linspace(0, 1, 49); GX, GY = np.meshgrid(x, x); Z = LI(Tr(*d["x"].T), d["z"])(GX, GY).filled(np.nan); Z = np.where(np.isfinite(Z), Z, GX+GY-2*GX*GY); b.clear(); b.axis("off"); b.set_xlim(0, 1); b.set_ylim(0, 1); b.text(0, .8, "Area of the film", fontsize=16); [(b.text(0, y, n, fontsize=16), b.text(.35, y, f"{v:.6f}", fontsize=16)) for y, n, v in ((.62, "Exact", f['frame_exact']), (.5, "FEniCSx", f['frame']), (.38, "GetFEM", g['frame']))]; head.set_text("A frame of four edges of a tetrahedron: Schwarz found this surface in the 19th century"); P = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0]])-.5
    for i in range(80): look(-60+i*1.6); a.plot_surface(GX-.5, GY-.5, Z-.5, facecolors=shade(GX-.5, GY-.5, Z-.5), rcount=60, ccount=60, linewidth=0, antialiased=False, shade=False); a.plot(*P.T, color=INK, lw=4); film.add(fig)
    film.close(fig)

def swirl_decay():
    d = np.load(W+"swirl_decay/openfoam/fields.npz"); f, o = (J(W+f"swirl_decay/{t}/swirl.json") for t in ("fenicsx", "openfoam")); s = np.array([[float(v) for v in l] for l in csv.reader(q for q in open(R+"/benchmarks/swirl_decay/data/spectral.csv") if q[0] not in "#t")]).T; T, Q = d["t"], d["seen"].astype(float); film = Film("swirl_decay", "swirls", fps=20); fig = plt.figure(figsize=(12, 6.6), facecolor=INK); fig.text(.02, .94, "Smooth swirls stretch each other, break up, and die out", fontsize=15, color="w"); a = fig.add_axes([.02, .06, .52, .85]); b = fig.add_axes([.62, .55, .35, .3], facecolor=INK); c = fig.add_axes([.62, .12, .35, .28], facecolor=INK); glow = LSC.from_list("glow", ["#0C2730", "#0B6E7F", "#8FD0D8", "#FFE2CF", "#FF7A3D"]); from scipy.interpolate import CubicSpline; loss = lambda t, e: -CubicSpline(t, e)(np.linspace(0, 12, 241), 1); g = np.linspace(0, 12, 241); L = [loss(np.array(q["t"]), np.array(q["e"])) for q in (f, o)]+[loss(s[0], s[1])]
    for t in np.r_[np.zeros(6), np.linspace(0, 12, 190), np.full(12, 12.)]:
        i = int(min(np.searchsorted(T, t, side="right")-1, len(T)-2)); w = (t-T[i])/(T[i+1]-T[i]); Z = (1-w)*Q[i]+w*Q[i+1]; F = np.vstack([np.hstack([Z[::-1, ::-1], Z[::-1]]), np.hstack([Z[:, ::-1], Z])]); a.clear(); a.imshow(F, cmap=glow, vmin=.3, vmax=13, origin="lower", interpolation="bicubic"); a.axis("off"); a.text(.03, .95, f"t = {t:.1f}", transform=a.transAxes, color="w", fontsize=13, va="top"); m = g <= t+1e-9
        for x, y, n in ((b, (s[1], f["e"], o["e"]), "Energy of the flow"), (c, None, "Energy lost per time")):
            x.clear(); X = ((s[0], s[1]), (f["t"], f["e"]), (o["t"], o["e"])) if y is not None else ((g, L[2]), (g, L[0]), (g, L[1]))
            for (p, v), col, lw, ls, nm in zip(X, ("#5d7f88", "#8FD0D8", "#FF7A3D"), (6, 2.4, 2), ("-", "-", "--"), ("Exact (Fourier series)", "FEniCSx", "OpenFOAM")): p, v = np.array(p), np.array(v); k = p <= (12 if lw == 6 else t)+1e-9; x.plot(p[k], v[k], color=col, lw=lw, ls=ls, label=nm)
            x.set_xlim(0, 12); x.set_ylim(0, .13 if y is not None else .0128); x.set_title(n, fontsize=10.5, color="w"); x.tick_params(colors="w"); [x.spines[z].set_visible(False) for z in ("top", "right")]; [x.spines[z].set_color("#4d7480") for z in ("left", "bottom")]
        c.set_xlabel("Time", color="w"); b.legend(loc="lower left", frameon=False, fontsize=9, labelcolor="w"); film.add(fig)
    film.close(fig)

def dented_ball():
    from scipy.ndimage import zoom; w_ = W+"dented_ball/"; d = np.load(w_+"fenicsx/fields.npz"); r, g = (J(f"{w_}{t}/ball.json") for t in ("fenicsx", "getfem")); X, D_, w = d["x"], d["depth"], d["w"].astype(float); s = np.sqrt(50.)/(12*.91)**.25; TOP = 1.5; film = Film("dented_ball", "dent", fps=20); fig = plt.figure(figsize=(12, 6.2)); fig.text(.02, .94, "Push into a ping-pong ball, and the dent gets corners", fontsize=15); a = fig.add_axes([-.03, -.08, .6, 1.04], projection="3d", computed_zorder=False); m = fig.add_axes([.58, .42, .235, .455]); b = fig.add_axes([.62, .11, .35, .22]); c_ = fig.add_axes([.83, .42, .16, .45]); c_.axis("off"); sun = np.array([-.5, -.45, .74]); sun /= np.linalg.norm(sun); skin, glow = np.array([255, 250, 242])/255, np.array([255, 110, 45])/255; x = np.linspace(X[0], X[-1], 201); GX, GY = np.meshgrid(x, x); rr = np.hypot(GX, GY); R_, T_ = np.meshgrid(np.linspace(0, 10.9, 95), np.linspace(0, 2*np.pi, 161)); from scipy.interpolate import RegularGridInterpolator as RGI
    for q in np.r_[np.zeros(8), np.linspace(0, 33, 170), np.full(18, 33.)]:
        i = int(np.clip(np.searchsorted(D_, q), 0, len(D_)-1)); k = max(i-1, 0); f = 1. if i == 0 else (q-D_[k])/max(D_[i]-D_[k], 1e-9); Z = w[i]*(q/D_[0]) if i == 0 else (1-f)*w[k]+f*w[i]; Z = zoom(Z, 201/121, order=3); h = x[1]-x[0]; cu = np.gradient(np.gradient(Z, h, axis=0), h, axis=0)+np.gradient(np.gradient(Z, h, axis=1), h, axis=1)-2/np.sqrt(12*.91); cu = np.clip(np.abs(cu)-2.4/np.sqrt(12*.91), 0, None); fz, fc = RGI((x, x), Z), RGI((x, x), cu); P_ = np.stack([R_*np.sin(T_), R_*np.cos(T_)], -1); zz = fz(P_)-R_**2/(2*np.sqrt(12*.91)); C = np.clip(fc(P_)/TOP, 0, 1); P = np.stack([s*R_*np.cos(T_), s*R_*np.sin(T_), zz], -1); N_ = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N_ /= np.linalg.norm(N_, axis=-1, keepdims=True)+1e-12; N_ *= np.sign(N_[..., 2:]+1e-9); sh = .42+.62*np.clip(N_@sun, 0, 1); col = (skin*(1-C[..., None])+glow*C[..., None])*sh[..., None]; a.clear(); a.plot_surface(P[..., 0], P[..., 1], P[..., 2], facecolors=np.clip(col, 0, 1), rstride=1, cstride=1, lw=0, antialiased=False, shade=False, clip_on=False); e = s*8.6; a.set_xlim(-e, e); a.set_ylim(-e, e); a.set_zlim(-e*1.0, e*.3); a.set_box_aspect((1, 1, .65)); a.view_init(52, -60); a.axis("off"); a.text2D(.5, .13, f"depth {q:.0f} thicknesses", transform=a.transAxes, ha="center", fontsize=12)
        m.clear(); m.imshow(np.where(rr < 10.9, cu, np.nan), cmap=LSC.from_list("fold", ["#F4F7F7", "#FFC494", "#FF7A3D", "#C93F12"]), vmin=0, vmax=TOP, origin="lower", extent=(-11, 11, -11, 11), interpolation="bicubic"); m.set_xlim(-10, 10); m.set_ylim(-10, 10); m.axis("off"); m.set_title("From above. Orange: where the shell is folded", fontsize=10)
        b.clear(); ex = np.array(r["round"]); b.plot(ex[:, 0], ex[:, 1], color="#8FA0A6", lw=1.6, ls="--", label="Exact, if the dent stayed round"); b.plot(g["depth"], g["force"], "o", mfc="none", color=ACC, ms=5, label="GetFEM"); o = np.array(r["depth"]) <= q+1e-9; b.plot(np.r_[0, np.array(r["depth"])[o]], np.r_[0, np.array(r["force"])[o]], color=MAIN, lw=2.6, label="FEniCSx"); b.axvline(r["first_exact"], color=INK, lw=1, ls=":"); b.text(r["first_exact"]+.4, .3, "exact: corners begin", fontsize=8.5); b.set_xlim(0, D_[-1]*1.02); b.set_ylim(0, None); b.set_xlabel("Depth / thickness"); b.set_title("Force x radius / (stiffness x thickness³)", fontsize=9.5); b.legend(loc="upper left", frameon=False, fontsize=8.5); [b.spines[z].set_visible(False) for z in ("top", "right")]
        n = int(np.array(r["corners"])[int(np.abs(D_-q).argmin())]); big = float(np.array(r["size"])[int(np.abs(D_-q).argmin())]); c_.clear(); c_.axis("off"); c_.text(.5, .55, f"{n}" if big > .12 else "round", fontsize=46 if big > .12 else 26, color=ACC if big > .12 else MAIN, ha="center"); c_.text(.5, .44, "corners" if big > .12 else "", fontsize=14, ha="center"); film.add(fig)
    film.close(fig)

def yoshimura_core():
    w_ = W+"yoshimura_core/"; f, g = ({k_: v_ for k_, v_ in J(f"{w_}{t}/tall.json").items() if "_" not in k_} for t in ("fenicsx", "getfem")); K = ("2.4", "5.1", "9.9"); D = {k: np.load(f"{w_}fenicsx/fields_{k}.npz") for k in K}; heat = LSC.from_list("dent", ["#C93F12", "#FF7A3D", "#FFC494", "#E4EDEF", "#8FD0D8"]); film = Film("yoshimura_core", "diamonds", fps=18); fig = plt.figure(figsize=(12, 7)); fig.text(.02, .94, "A thin cylinder over a rigid core, pushed together: the gap sets the size of the diamonds", fontsize=15); A = [fig.add_axes([x, .0, .5, .9], projection="3d", computed_zorder=False) for x in (-.14, .04, .22)]; b = fig.add_axes([.64, .53, .33, .3]); c_ = fig.add_axes([.64, .11, .33, .27]); sun = np.array([.55, -.65, .53]); sun = sun/np.linalg.norm(sun); L = 322/51.2; end = min(float(d["e"][-1]) for d in D.values()); M = [l.strip().split(",") for l in open(R+"/benchmarks/yoshimura_core/data/seffen2014.csv") if l[0] not in "#k"]; note = fig.text(.02, .885, "", fontsize=12)
    for q in np.r_[np.zeros(6), np.linspace(0, .006, 50), np.linspace(.006, end, 60), np.full(14, end)]:
        for a, k in zip(A, K):
            d = D[k]; e = d["e"]; i = int(np.clip(np.searchsorted(e, q)-1, 0, len(e)-2)); u = np.clip((q-e[i])/(e[i+1]-e[i]), 0, 1); Z = ((1-u)*d["w"][i]+u*d["w"][i+1]).astype(float) if q > e[0] else 0*d["w"][0].astype(float); Z = np.concatenate([Z, Z[:, -2::-1]], 1); n = max(1, Z.shape[0]//120); Z = Z[::n, ::2]; T_, X = np.meshgrid(np.linspace(0, 2*np.pi, Z.shape[1]), np.linspace(0, L*(1-q), Z.shape[0])); deep = float(k)/100; r = 1+1.6*Z; P = np.stack([r*np.cos(T_), r*np.sin(T_), X], -1); N_ = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N_ /= np.linalg.norm(N_, axis=-1, keepdims=True); c = heat(np.clip(.6+.6*Z/deep, 0, 1))[..., :3]*(.4+.7*np.clip(N_@sun, 0, 1)[..., None]); a.clear(); a.plot_surface(P[..., 0], P[..., 1], P[..., 2], facecolors=np.clip(c, 0, 1), rstride=1, cstride=1, lw=0, antialiased=False, shade=False); th = np.linspace(0, 2*np.pi, 40); [a.plot_surface(np.outer([0, 1.12], np.cos(th)), np.outer([0, 1.12], np.sin(th)), np.full((2, 40), z), color="#5E6E74", lw=0, zorder=o_) for z, o_ in ((-.02, 0), (L*(1-q)+.02, 9))]; a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05); a.set_zlim(0, L); a.set_box_aspect((1, 1, L/2.1), zoom=1.0); a.patch.set_alpha(0); a.view_init(12, -60); a.axis("off"); a.text2D(.5, .0, f"gap {k} %", transform=a.transAxes, ha="center", fontsize=12)
        note.set_text(f"pushed together by {100*q:.1f} %"); b.clear(); [b.plot(float(m[1]), float(m[3]), "o", color=ACC, ms=8, label="Measured (Seffen and Stott 2014)" if m[1] == "2.4" else None) for m in M if m[0] == "around"]; b.plot([r["gap"] for r in f.values()], [r["around1"] for r in f.values()], "o", mfc="none", mew=2, color=MAIN, ms=13, label="FEniCSx, pattern just formed"); b.plot([r["gap"] for r in g.values()], [r["around1"] for r in g.values()], "x", mew=2, color=INK, ms=8, label="GetFEM, pattern just formed"); b.plot([r["gap"] for r in f.values()], [r["around"] for r in f.values()], ls="--", color=MAIN, lw=1.3, label="FEniCSx, pushed further"); b.set_xlim(0, 11); b.set_ylim(0, 12); b.set_xlabel("Gap between cylinder and core, %"); b.set_title("Diamonds around", fontsize=10.5); b.legend(frameon=False, fontsize=9, loc="lower left"); c_.clear()
        for k, col in zip(("2.4", "5.1"), (MAIN, ACC)): h = np.array([[100*x, y] for x, y in zip(f[k]["he"], f[k]["h"]) if y and x < q+1e-9 and x > .004]); len(h) and c_.plot(h[:, 0], h[:, 1], color=col, lw=2.2); c_.plot([100*float(m[2]) for m in M if m[0] == "height" and m[1] == k], [float(m[3]) for m in M if m[0] == "height" and m[1] == k], "o", color=col, ms=5, label=f"gap {k} %")
        c_.set_xlim(0, 4); c_.set_ylim(0, 1.6); c_.set_xlabel("Pushed together by, %"); c_.set_title("Height of a diamond / radius. Dots measured, lines FEniCSx", fontsize=10); c_.legend(frameon=False, fontsize=9, loc="lower left"); [x.spines[z].set_visible(False) for x in (b, c_) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def falling_slinky():
    from matplotlib.collections import LineCollection
    d = {k: np.load(W+f"falling_slinky/{k}/fields.npz") for k in ("lammps", "chrono")}; r = J(W+"falling_slinky/lammps/slinky.json"); film = Film("falling_slinky", "fall", fps=30); fig = plt.figure(figsize=(11, 6.6)); fig.text(.02, .94, "Let go of a Slinky, and its lower end waits in mid-air", fontsize=15); a = fig.add_axes([.02, .03, .5, .87]); b = fig.add_axes([.62, .13, .35, .7]); K = (("metal", 86, "#6F8790", 35, "Metal"), ("plastic", 39, "#FF7A3D", 40, "Plastic")); T = np.r_[np.zeros(12), np.linspace(0, .3, 130), np.full(14, .3)]
    for t in T:
        a.clear(); a.plot([-120, 300], [0, 0], color="#C3D0D3", lw=1)
        for j, (k, turns, col, rad, n) in enumerate(K):
            q = d["lammps"]; tt, z = q[k+"_t"], q[k+"_z"]; i = int(np.clip(np.searchsorted(tt, t), 1, len(tt)-1)); w = (t-tt[i-1])/(tt[i]-tt[i-1]); Z = z[i-1]+np.clip(w, 0, 1)*(z[i]-z[i-1]); p = np.linspace(0, 1, turns*24); ph = 2*np.pi*turns*p; y = np.interp(p, np.linspace(0, 1, len(Z)), Z); x0 = 190*j; X = x0+rad*np.sin(ph); Y = y+rad*.22*np.cos(ph); S_ = np.stack([np.c_[X[:-1], Y[:-1]], np.c_[X[1:], Y[1:]]], 1); back = np.cos(ph[:-1]) > 0; from matplotlib.colors import to_rgb; c = np.array(to_rgb(col)); a.add_collection(LineCollection(S_[back], colors=[tuple(.55*c+.45)], lw=1.5)); a.add_collection(LineCollection(S_[~back], colors=[tuple(c)], lw=2.2)); a.plot([x0-75, x0+75], [z[0, -1]-14]*2, color=INK, lw=1, ls=":"); a.text(x0, 60, n, ha="center", fontsize=11.5)
        a.set_xlim(-110, 300); a.set_ylim(-1360, 110); a.axis("off"); a.text(95, -640, f"{t:.2f} s", fontsize=15, ha="center")
        b.clear()
        for k, turns, col, rad, n in K:
            q = d["lammps"]; m = q[k+"_t"] <= t+1e-9; b.plot(q[k+"_t"][m], q[k+"_z"][m, 0]/1e3, color=col, lw=2.6, label=n+", top"); b.plot(q[k+"_t"][m], q[k+"_z"][m, -1]/1e3, color=col, lw=2.6, ls="--", label=n+", lower end"); c_ = d["chrono"]; h = (c_[k+"_t"] <= t+1e-9); h = np.where(h)[0][::12]; b.plot(c_[k+"_t"][h], c_[k+"_z"][h, 0]/1e3, "o", mfc="none", color=INK, ms=4.5); b.axvline(r[k]["end_exact"], color=col, lw=1, ls=":")
        b.set_xlim(0, .3); b.set_ylim(-1.78, .05); b.set_xlabel("Seconds"); b.set_title("Height, m. Rings: Chrono. Dotted: exact end of the collapse", fontsize=9.5); b.legend(loc="lower left", frameon=False, fontsize=9); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def bridge_snaps():
    r = J(W+"bridge_snaps/fenicsx/bridge.json"); g = J(W+"bridge_snaps/getfem/bridge.json"); d = np.load(W+"bridge_snaps/fenicsx/fields_610.npz"); film = Film("bridge_snaps", "snap", fps=25); fig = plt.figure(figsize=(11, 6.2)); fig.text(.02, .94, "Voltage pulls a tiny silicon bridge down until it snaps", fontsize=15); a = fig.add_axes([.02, .14, .55, .68]); b = fig.add_axes([.65, .13, .32, .69]); x, A_, U_, f_ = d["x"], d["a"], d["u"].astype(float), d["f"].astype(float); xs, ys = np.unique(x[:, 0].round(6)), np.unique(x[:, 1].round(6)); nx, ny = len(xs), len(ys); gy = ys < 1e-9; c = np.array(r["610"]["curve"]); top = r["610"]["volt"]; s0 = r["610"]["sink"]; path_ = np.r_[np.zeros(8), np.linspace(0, 1, 90)]; frames = [("up", v*top) for v in path_]+[("hold", top)]*10+[("fall", q) for q in np.linspace(s0, .985, 9)]+[("down", .985)]*28; up = c[:, 0] <= s0+1e-9; cv, ca = np.r_[c[up, 1], top], np.r_[c[up, 0], s0]
    for k, v in frames:
        q = np.interp(v, cv, ca) if k in ("up", "hold") else v; qs = A_/2.07; i = np.interp(min(q, qs[-1]), qs, np.arange(len(qs))); j = int(min(i, len(qs)-2)); w = i-j; U = (1-w)*U_[j]+w*U_[j+1]; f = (1-w)*f_[j]+w*f_[j+1]
        if q > qs[-1]: U = U*q/qs[-1]
        X, Y = (x[:, 0]+0*U[:, 0]).reshape(ny, nx), (x[:, 1]+U[:, 1]).reshape(ny, nx); gap = (Y[gy][-1]-Y[gy][0]); E = np.tile((v if k in ("up", "hold") else top)/np.maximum(gap, .12), (gy.sum(), 1)); a.clear()
        for sg in (0, 1): XX = X if sg == 0 else 610-X; a.pcolormesh(XX[gy], Y[gy], E, cmap=HEAT, vmin=0, vmax=top/.9, shading="gouraud", rasterized=True); sol = ys > -1e-9; a.fill(np.r_[XX[sol][0], XX[sol][-1][::-1]], np.r_[Y[sol][0], Y[sol][-1][::-1]], color=MAIN, lw=0)
        a.fill_between([-30, 640], -2.07-.45, -2.07, color="#C99A2E", lw=0); a.fill_between([-30, 0], -2.07, 2.12, color="#8FA0A6", lw=0); a.fill_between([610, 640], -2.07, 2.12, color="#8FA0A6", lw=0); a.set_xlim(-30, 640); a.set_ylim(-2.7, 3.2); a.set_yticks([]); a.set_xticks([0, 305, 610]); a.set_xlabel("Micrometres. The height is drawn 80 times larger"); a.set_title(f"{v:.2f} V" if k in ("up", "hold") else "Snap!", fontsize=14, color=INK if k in ("up", "hold") else ACC); [a.spines[z].set_visible(False) for z in ("top", "right", "left")]; a.text(305, -2.34, "electrode", ha="center", va="center", fontsize=9.5, color="w")
        b.clear(); b.plot(c[up, 1].tolist()+[top], ca, color=MAIN, lw=2.6, label="FEniCSx"); b.plot([top]+c[~up, 1].tolist(), [s0]+c[~up, 0].tolist(), color=MAIN, lw=1.6, ls=":", label="no stable balance"); gc = np.array(g["610"]["curve"]); b.plot(gc[::4, 1], gc[::4, 0], "o", mfc="none", color=INK, ms=6, label="GetFEM"); b.axvline(8.76, color=ACC, ls="--", lw=1.8, label="snapped here when measured"); b.plot(v if k in ("up", "hold") else top, q, "o", ms=12, color=ACC, zorder=5); b.set_xlim(0, 10); b.set_ylim(1.02, 0); b.set_xlabel("Volt"); b.set_title("How far the middle has sunk, share of the gap", fontsize=10); b.legend(loc="lower left", frameon=False, fontsize=9.5); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def ketchup_bostwick():
    d = np.load(W+"ketchup_bostwick/fenicsx/fields.npz"); r, g = (J(W+f"ketchup_bostwick/{t}/ketchup.json") for t in ("fenicsx", "getfem")); film = Film("ketchup_bostwick", "channel", fps=20); fig = plt.figure(figsize=(11, 6.4)); fig.text(.02, .94, "Ketchup starts fast and then hardly moves", fontsize=15); K = [("syrup", "#D9820B", "Syrup, n = 1"), ("yoghurt", "#E3B7A5", "Yoghurt, n = 0.5"), ("ketchup", "#C4231C", "Ketchup, n = 0.25")]; A = [fig.add_axes([.03, .64-.27*i, .5, .2]) for i in range(3)]; b = fig.add_axes([.61, .13, .36, .7]); times = np.r_[np.zeros(8), np.geomspace(1e-3, 5e2, 130), np.full(10, 5e2)]
    for q in times:
        for a, (k, col, n) in zip(A, K):
            x, t, h = d[k+"_x"], d[k+"_t"], d[k+"_h"]; i = int(np.clip(np.searchsorted(t, q), 0, len(t)-1)); j = max(i-1, 0); s = 0 if i == j else (q-t[j])/(t[i]-t[j]); H = h[j]+np.clip(s, 0, 1)*(h[i]-h[j]); a.clear(); a.fill_between(x, 0, H, color=col, lw=0); a.plot([0, 0, 5.4], [1.15, 0, 0], color="#4a5f66", lw=3); a.plot([1.06, 1.06], [1.0 if q > 0 else 0, 2.1 if q > 0 else 1.15], color="#4a5f66", lw=3); a.set_xlim(-.05, 5.4); a.set_ylim(-.03, 1.25); a.axis("off"); a.set_title(n, fontsize=11, loc="left", color=col if k != "yoghurt" else "#A8705B"); [a.plot([v, v], [-.03, -.0], color="#4a5f66", lw=1) for v in range(1, 6)]
        b.clear(); T = np.geomspace(1e-3, 5e2, 60)
        for k, col, n in K: e = r[k]; b.loglog(T, e["c_exact"]*T**e["power_exact"], color=col, lw=6, alpha=.25); tt, ee = np.array(e["t"]), np.array(e["edge"]); m = (tt > 1e-4) & (tt <= max(q, 1e-9)); b.loglog(tt[m], ee[m], color=col, lw=2.4, label=f"time to the power 1/{1/e['power_exact']:.0f}")
        b.set_xlim(1e-3, 5e2); b.set_ylim(.8, 6.5); b.set_yticks([1, 2, 5]); b.set_yticklabels(["1", "2", "5"]); b.minorticks_off(); b.set_xlabel("Time"); b.set_title("How far the edge gets. Broad lines: exact", fontsize=10.5); b.legend(loc="upper left", frameon=False, fontsize=10) if q > 0 else None; [b.spines[s].set_visible(False) for s in ("top", "right")]; film.add(fig)
    film.close(fig)

def sinking_sphere():
    from scipy.interpolate import LinearNDInterpolator as LND; w = W+"sinking_sphere/"; r, g = J(w+"fenicsx/sphere.json"), J(w+"getfem/sphere.json"); film = Film("sinking_sphere", "sink", fps=25); fig = plt.figure(figsize=(11, 6.6)); fig.text(.02, .94, "A plastic ball sinks in oil, thick or thin", fontsize=15); A = [fig.add_axes([x, .1, .25, .76]) for x in (.01, .27)]; b = fig.add_axes([.62, .13, .35, .7]); X, Z = np.meshgrid(np.linspace(0, 50, 60), np.linspace(0, 160, 190)); D_ = {}
    for k in ("E1", "E4"): d = np.load(w+f"fenicsx/fields_{k}.npz"); D_[k] = (d["x"], d["s"], d["u"])
    def zed(z, s): return np.where(z < 118, z*(1-s/118), np.where(z > 137, z-s*(160-z)/23, z-s))
    def ref(z, s): a = z/(1-s/118); b_ = (z+s*160/23)/(1+s/23); return np.where(a < 118, a, np.where(b_ > 137, b_, z+s))
    names = {"E1": "Thick oil, Re = 1.5", "E4": "Thin oil, Re = 31.9"}; cols = {"E1": MAIN, "E2": "#5BA3AE", "E3": "#E8A23D", "E4": ACC}
    for i in range(110):
        t = i*.0405
        for a, k in zip(A, ("E1", "E4")):
            x, S_, U_ = D_[k]; q = r[k]; T_ = np.array(q["t"]); j = int(np.clip(np.interp(t, T_[::5][:len(S_)], np.arange(len(S_))).round(), 0, len(S_)-1)); s = S_[j]; f = LND(x, np.hypot(*U_[j].T))(X, ref(Z, s)); f = np.nan_to_num(f); a.clear(); a.imshow(np.hstack([f[:, ::-1], f]), origin="lower", extent=(-50, 50, 0, 160), cmap=HEAT, vmin=0, vmax=(36 if k == "E1" else 120)); u_ = LND(x, U_[j]); gx, gz = np.meshgrid(np.arange(4, 50, 8.), np.arange(6, 158, 9.)); v = np.nan_to_num(u_(gx, ref(gz, s))); n = np.hypot(v[..., 0], v[..., 1])/(36 if k == "E1" else 120); ok = n > .02; m = .5*n**.4/np.maximum(np.hypot(v[..., 0], v[..., 1]), 1e-9)
            for sg in (1, -1): a.quiver(sg*gx[ok], gz[ok], (sg*v[..., 0]*m)[ok], (v[..., 1]*m)[ok], color="#274b55", scale=8, width=.006)
            a.add_patch(plt.Circle((0, 127.5-s), 7.5, color=INK, zorder=5)); a.set_xticks([]); a.set_yticks([]); a.set_title(names[k], fontsize=11); a.text(0, -9, f"{min(t, T_[-1]):.2f} s", ha="center", fontsize=11)
        b.clear()
        for k in ("E4", "E3", "E2", "E1"): q = r[k]; T_, V_ = np.array(q["t"]), np.array(q["speed"]); o = T_ <= t; b.plot(T_[o], V_[o], color=cols[k], lw=2.6); b.axhline(q["measured"], color=cols[k], lw=1.3, ls="--"); b.text(4.45, q["measured"]+2, f"measured {q['measured']:.1f}, FEniCSx {q['top']:.1f}, GetFEM {g[k]['top']:.1f}", color=cols[k], ha="right", fontsize=9.5)
        b.set_xlim(0, 4.5); b.set_ylim(0, 138); b.set_xlabel("Seconds"); b.set_title("Speed of the ball, mm/s. Dashed: fastest measured", fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def taylor_couette():
    from scipy.interpolate import griddata; d = np.load(W+"taylor_couette/fenicsx/fields.npz"); e = J(W+"taylor_couette/fenicsx/couette.json"); o = J(W+"taylor_couette/openfoam/couette.json"); g = J(W+"taylor_couette/getfem/couette.json"); H = float(d["H"]); r, z = np.linspace(1, 2, 42), np.linspace(0, H, 60); RR, ZZ = np.meshgrid(r, z); at = lambda x, f: np.where(np.isnan(q := griddata(x, f, (RR, ZZ), method="cubic")), griddata(x, f, (RR, ZZ), method="nearest"), q); v, eig, ur, uz = at(d["x"], d["v"]), at(d["x"], d["eig"]), at(d["xu"], d["u"][:, 0]), at(d["xu"], d["u"][:, 1]); base = -RR/3+4/3/RR; dv = v-base; film = Film("taylor_couette", "rings", fps=20); fig = plt.figure(figsize=(11, 6)); fig.text(.02, .94, "Turn the inner cylinder faster, and the liquid breaks up into rings", fontsize=15); a = fig.add_axes([.0, .0, .5, .92], projection="3d", computed_zorder=False); b = fig.add_axes([.53, .1, .14, .72]); c = fig.add_axes([.75, .13, .23, .66]); th = np.linspace(-.0, 1.5*np.pi, 60); rep = 6; Z6 = np.concatenate([q*H+(z if q % 2 == 0 else H-z[::-1])[(0 if q == 0 else 1):] for q in range(rep)]); mir = lambda f, s: np.vstack([(f if q % 2 == 0 else s*f[::-1])[(0 if q == 0 else 1):] for q in range(rep)]); V6, U6, W6 = mir(v, 1), mir(ur, 1), mir(uz, -1); B6 = np.tile(base[0], (len(Z6), 1)); top = Z6[-1]; rng = np.random.default_rng(1); P = np.c_[rng.uniform(1.04, 1.96, 230), rng.uniform(.05, top-.05, 230)]; from scipy.interpolate import RegularGridInterpolator as RGI
    for i in range(150):
        s = np.clip((i-25)/70, 0, 1); s = s*s*(3-2*s); F = B6+s*(V6-B6); a.clear(); k = slice(None, None, 3); col = HEAT(np.clip(F, 0, 1))
        for ang in (0, 1.5*np.pi): a.plot_surface(np.tile(r, (len(Z6[k]), 1))*np.cos(ang), np.tile(r, (len(Z6[k]), 1))*np.sin(ang), np.tile(Z6[k, None], (1, len(r))), facecolors=col[k], rstride=1, cstride=2, lw=0, antialiased=False, shade=False, zorder=3)
        T_, Zt = np.meshgrid(th, Z6[k]); a.plot_surface(2*np.cos(T_), 2*np.sin(T_), Zt, color="#DCEAED", lw=0, shade=False, zorder=1); t2 = np.linspace(0, 2*np.pi, 50); T2, Zt = np.meshgrid(t2, [0, top]); a.plot_surface(.985*np.cos(T2), .985*np.sin(T2), Zt, color="#7C949C", lw=0, shade=True, zorder=2); a.set_xlim(-1.45, 1.45); a.set_ylim(-1.45, 1.45); a.set_zlim(.4, top-.4); a.set_box_aspect((1, 1, 1.75)); a.view_init(16, -45); a.axis("off")
        fu, fw = RGI((Z6, r), s*U6, bounds_error=False, fill_value=0), RGI((Z6, r), s*W6, bounds_error=False, fill_value=0)
        for _ in range(4): q = P[:, ::-1]; P = P+.09*np.c_[fu(q), fw(q)]; P[:, 0] = np.clip(P[:, 0], 1.01, 1.99); P[:, 1] = np.clip(P[:, 1], .01, top-.01)
        b.clear(); b.pcolormesh(r, Z6, F, cmap=HEAT, vmin=0, vmax=1, shading="gouraud", rasterized=True); b.plot(P[:, 0], P[:, 1], "o", ms=2.6, color="w"); b.set_xlim(1, 2); b.set_ylim(0, top); b.set_xticks([1, 2]); b.set_xticklabels(["inner\nwall", "outer\nwall"], fontsize=9); b.set_yticks([]); b.set_title("Cut through the gap", fontsize=10); Re = 60+40*s
        c.clear(); c.axvline(e["critical_exact"], color="#8FA0A6", lw=1.5, ls="--"); c.plot([55, e["critical_exact"]], [1, 1], color=INK, lw=2); c.plot([e["critical_exact"], 100], [1, e["torque"]], color="#C3D0D3", lw=1.2, ls=":"); c.plot(100, e["torque"], "o", ms=11, color=MAIN, label="FEniCSx, GetFEM"); c.plot(100, o["torque"], "o", ms=16, mfc="none", mew=2, color=ACC, label="OpenFOAM"); c.set_xlim(55, 105); c.set_ylim(.9, 1.45); c.set_xticks([60, e["critical_exact"], 100]); c.set_xticklabels(["60", f"{e['critical_exact']:.2f}\nrings begin", "100"], fontsize=9.5); c.set_title("Torque / torque without rings", fontsize=10); c.legend(loc="lower right", frameon=False, fontsize=9, labelspacing=1); c.set_xlabel("Reynolds number"); [c.spines[q].set_visible(False) for q in ("top", "right")]; film.add(fig)
    film.close(fig)

def flipping_handle():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection; from matplotlib.colors import LightSource
    d = np.load(W+"flipping_handle/chrono/fields.npz"); l = J(W+"flipping_handle/lammps/handle.json"); e = J(W+"flipping_handle/chrono/handle.json"); t, R = d["t"], d["R"].astype(float); film = Film("flipping_handle", "flip", fps=30); fig = plt.figure(figsize=(11, 5.6), facecolor=INK); fig.text(.02, .93, "Nothing pushes this handle. It flips over all the same", fontsize=15, color="w"); a = fig.add_axes([.0, .0, .55, .92], projection="3d", facecolor=INK); b = fig.add_axes([.61, .16, .36, .62], facecolor=INK); I_ = np.array([4.65636364, 7.7, 12.35636364]); n = I_*np.array([.01, 1, 0]); n /= np.linalg.norm(n); u = np.array([1, 0, 0])-n*n[0]; u /= np.linalg.norm(u); Q = np.array([u, np.cross(n, u), n]); th = np.linspace(0, 2*np.pi, 17); body = []
    def rod(p, q, r):
        p, q = np.array(p, float), np.array(q, float); k = (q-p)/np.linalg.norm(q-p); s = np.cross(k, [0, 0, 1.]); w = np.cross(k, s); c = [p+r*f*(np.cos(x)*s+np.sin(x)*w)+k*o for f, o in ((0, -.0), (1, 0))for x in th]; P0 = np.array([p+r*(np.cos(x)*s+np.sin(x)*w) for x in th]); L = np.linspace(0, np.linalg.norm(q-p), 9); [body.append([P0[i]+k*g, P0[i+1]+k*g, P0[i+1]+k*h, P0[i]+k*h]) for g, h in zip(L, L[1:]) for i in range(16)]; body.append(P0[:-1]); body.append(P0[:-1]+k*L[-1])
    rod((-1.05, .236, 0), (1.05, .236, 0), .13); rod((0, .15, 0), (0, -.99, 0), .13); col = ["#ff7a3d"]*130+["#8fd0d8"]*130; from matplotlib.colors import to_rgb; C = np.array([to_rgb(c) for c in col]); sun = np.array([-.4, -.75, .55]); sun /= np.linalg.norm(sun)
    for i in range(0, int(12.6/.01), 3):
        M = Q@R[i]; F = [np.asarray(f)@M.T for f in body]; a.clear(); N = [np.cross(f[1]-f[0], f[2]-f[1]) for f in F]; g = np.array([abs(np.dot(v, sun))/np.linalg.norm(v) if np.dot(v, sun)*1 != 0 else 0 for v in N]); out = np.array([np.dot(v, f.mean(0)-0) for v, f in zip(N, F)]); a.add_collection3d(Poly3DCollection(F, facecolors=np.clip(C*(.38+.62*g[:, None]), 0, 1), edgecolor="none")); a.plot([0, 0], [0, 0], [-1.5, 1.5], color="#4d7480", lw=1, ls="--", zorder=0); a.set_xlim(-.95, .95); a.set_ylim(-.95, .95); a.set_zlim(-.95, .95); a.set_box_aspect((1, 1, 1)); a.view_init(14, -70); a.axis("off")
        b.clear(); j = np.array(l["t"]); b.plot(j, l["up"], color="#ff7a3d", lw=5, alpha=.45, label="LAMMPS"); k = t <= t[i]+1e-9; b.plot(t[k], (Q@R[k])[:, 2, 1], color="#8fd0d8", lw=2, label="Chrono"); [b.axvline(e["first_exact"]+q*e["flip_exact"], color="#4d7480", lw=1.2, ls="--") for q in range(4)]; b.set_xlim(0, 12.6); b.set_ylim(-1.15, 1.15); b.set_yticks([-1, 0, 1]); b.set_yticklabels(["below", "level", "above"]); b.set_xlabel("Seconds", color="w"); b.set_title(f"Which side the orange bar is on. Dashed: exact flips, every {e['flip_exact']:.4f} s", fontsize=10, color="w"); b.tick_params(colors="w"); [b.spines[s].set_visible(False) for s in ("top", "right")]; [b.spines[s].set_color("#4d7480") for s in ("left", "bottom")]; b.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False, labelcolor="w", fontsize=10); film.add(fig)
    film.close(fig)

def steel_team13():
    r = J(W+"steel_team13/fenicsx/team13.json"); g = J(W+"steel_team13/getfem/team13.json"); fig = plt.figure(figsize=(11.4, 6)); fig.text(.02, .94, "Thin steel sheets lead magnetism out of a coil", fontsize=15); a = fig.add_axes([.0, .02, .5, .88], projection="3d"); from mpl_toolkits.mplot3d.art3d import Poly3DCollection; m = np.array(r["measured"]); B_ = np.array(r["B"])
    def box(x, y, z, v): X0, Y0, Z0 = ([q[0], q[1]] for q in (x, y, z)); V = np.array([[p, q, s] for p in X0 for q in Y0 for s in Z0]); F = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]; a.add_collection3d(Poly3DCollection([V[f] for f in F], facecolor=HEAT(np.clip(v/1.4, 0, 1)), edgecolor="#5c7077", lw=.15))
    zc = np.array([0, 10, 20, 30, 40, 50, 60]); xc = np.array([2.1, 10, 20, 30, 40, 50, 60, 80, 100, 110, 122.1]); zs = np.array([60, 50, 40, 30, 20, 10, 0])
    for s in (1, -1):
        for z0, z1 in zip(np.linspace(0, 63.2, 13), np.linspace(0, 63.2, 13)[1:]): v = np.interp((z0+z1)/2, zc, B_[:7]); box((-1.6, 1.6), (-25, 25), (s*z0, s*z1), v); [box((q*122.1, q*125.3), (q*15, q*65), (s*z0, s*z1), np.interp((z0+z1)/2, zs[::-1], B_[18:][::-1])) for q in (1, -1)]
        for x0, x1 in zip(np.linspace(2.1, 122.1, 21), np.linspace(2.1, 122.1, 21)[1:]): v = np.interp((x0+x1)/2, xc, B_[7:18]); [box((q*x0, q*x1), (q*15, q*65), (s*60, s*63.2), v) for q in (1, -1)]
    th = np.linspace(0, np.pi/2, 9); ring = lambda k: np.vstack([np.c_[cx+k*np.cos(th+o), cy+k*np.sin(th+o)] for cx, cy, o in ((50, 50, 0), (-50, 50, np.pi/2), (-50, -50, np.pi), (50, -50, 1.5*np.pi))]); i_, o_ = ring(25), ring(50); a.add_collection3d(Poly3DCollection([[(*p[j], z) for p, j, z in ((q, k, -50), (q, (k+1) % 36, -50), (q, (k+1) % 36, 50), (q, k, 50))] for q in (i_, o_) for k in range(36)]+[[(*i_[k], z), (*i_[(k+1) % 36], z), (*o_[(k+1) % 36], z), (*o_[k], z)] for z in (-50, 50) for k in range(36)], facecolor=MAIN, alpha=.16, edgecolor=MAIN, lw=.15)); a.set_xlim(-105, 105); a.set_ylim(-105, 105); a.set_zlim(-75, 75); a.set_box_aspect((1, 1, .72)); a.view_init(24, -62); a.axis("off"); a.text2D(.2, .02, "Orange: strong magnetism in the steel. Blue: the coil", transform=a.transAxes, fontsize=10)
    b = fig.add_axes([.57, .13, .41, .72]); k = np.arange(1, 26); b.plot(k, B_, color=MAIN, lw=2.4, label="FEniCSx, vector potential"); b.plot(k, g["B"], color="#8FA0A6", lw=1.8, ls=(0, (4, 3)), label="GetFEM, scalar potential"); b.plot(k, m, "o", color=ACC, ms=6, label="Measured"); [b.axvline(q, color="#C5D2D5", lw=1) for q in (7.5, 18.5)]; [b.text(q, 1.62, t, fontsize=9.5, ha="center", color="#5c7077") for q, t in ((4, "sheet in the coil,\nfrom middle to top"), (13, "sheet above the coil,\nfrom inside to outside"), (22, "sheet outside,\nfrom top to middle"))]; b.set_ylim(0, 1.8); b.set_xlabel("Place in the steel"); b.set_title("Flux density in the steel, T", fontsize=10.5); b.legend(loc="lower right", frameon=False, fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; picture("steel_team13", "sheets", fig)

def honey_spreading():
    d = np.load(W+"honey_spreading/fenicsx/fields.npz"); r = J(W+"honey_spreading/fenicsx/honey.json"); g = J(W+"honey_spreading/getfem/honey.json"); film = Film("honey_spreading", "honey", fps=20); fig = plt.figure(figsize=(11, 6.6)); fig.text(.02, .94, "Honey spreads ever more slowly, by a simple law", fontsize=15); a = fig.add_axes([.0, .3, .56, .62], projection="3d"); c = fig.add_axes([.05, .09, .48, .2]); b = fig.add_axes([.64, .12, .33, .7]); x, t, h = d["round_x"], d["round_t"], d["round_h"]; hc = LSC.from_list("honey", ["#7A3A05", "#D9820B", "#FFB52E"]); ang = np.linspace(0, 2*np.pi, 73); times = np.r_[np.zeros(8), np.geomspace(3e-3, 3e4, 130)]; R_ = np.linspace(0, 1, 60)**.8
    for q in times:
        i = int(np.abs(t-q).argmin()); H = h[i]; e = x[np.where(H > 1.2e-3)[0][-1]]; rr = R_*e; z = np.interp(rr, x, H); a.clear(); X, A_ = np.meshgrid(rr, ang); Z = np.tile(z, (len(ang), 1)); a.plot_surface(X*np.cos(A_), X*np.sin(A_), Z, facecolors=hc(np.clip(.35+.5*np.gradient(-z, rr+1e-9*np.arange(60))*np.cos(ang[:, None]-2.2)*.6+.25, 0, 1)), rstride=1, cstride=1, lw=0, antialiased=False, shade=False, clip_on=False); th = np.linspace(0, 2*np.pi, 80); a.plot(3.3*np.cos(th), 3.3*np.sin(th), 0*th, color="#C3D0D3", lw=2, clip_on=False); a.set_xlim(-2.3, 2.3); a.set_ylim(-2.3, 2.3); a.set_zlim(0, 1.6); a.set_box_aspect((1, 1, .42)); a.view_init(28, -60); a.axis("off")
        c.clear(); c.fill_between(np.r_[-x[::-1], x], 0, np.r_[H[::-1], H], color="#E8930C", lw=0); c.set_xlim(-3.4, 3.4); c.set_ylim(0, 1.05); c.set_yticks([]); c.set_title("Cut through the middle", fontsize=10); [c.spines[s].set_visible(False) for s in ("top", "right", "left")]
        b.clear(); k = r["round"]; tt = np.geomspace(1e-3, 3e4, 50); b.loglog(tt, k["c_exact"]*tt**.125, color=INK, lw=5, alpha=.22, label="Exact: time to the power 1/8"); T = np.array(k["t"]); m = (T > 0) & (T <= q+1e-9); b.loglog(T[m], np.array(k["edge"])[m], color=ACC, lw=2.4, label="Calculated"); b.set_xlim(1e-3, 3e4); b.set_ylim(.3, 5); b.set_yticks([.5, 1, 2, 4]); b.set_yticklabels(["0.5", "1", "2", "4"]); b.minorticks_off(); b.set_xlabel("Time"); b.set_title("Radius of the blob", fontsize=10.5); b.legend(loc="upper left", frameon=False, fontsize=10); [b.spines[s].set_visible(False) for s in ("top", "right")]; film.add(fig)
    film.close(fig)

def capillary_wave():
    w = W+"capillary_wave/"; Q = {t: J(w+t+"/wave.json") for t in ("fenicsx", "openfoam")}; film = Film("capillary_wave", "wave", fps=20); fig = plt.figure(figsize=(11, 6.4)); fig.text(.02, .94, "A wave of 2.6 mm swings by surface tension alone", fontsize=15); L = [fig.add_axes([.02, .5, .25, .34]), fig.add_axes([.02, .06, .25, .34])]; P = [fig.add_axes([.35, .55, .63, .3]), fig.add_axes([.35, .1, .63, .3])]; x = np.linspace(0, 1, 200)
    for i in list(range(150))+[149]*16:
        for a, b, (k, n) in zip(L, P, (("water_air", "Water and air"), ("novec_water", "Oil and water"))):
            q = Q["fenicsx"][k]; T = q["t"][-1]; t = T*i/149; h = np.interp(t, Q["openfoam"][k]["t"], Q["openfoam"][k]["h"]); y = .5+.28*h*np.cos(2*np.pi*(x-.5)); a.clear(); a.fill_between(x, 0, y, color=MAIN if k == "water_air" else ACC, lw=0); a.fill_between(x, y, 1, color="#EAF3F4" if k == "water_air" else MAIN, lw=0, alpha=1 if k == "water_air" else .8); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([]); a.set_title(n+" (height drawn 13 times larger)", fontsize=10); [z.set_visible(False) for z in a.spines.values()]; b.clear(); s = np.linspace(0, t, 400); b.axhline(0, color="#C5D2D5", lw=1); b.plot(1e3*s, np.exp(-q["damping_exact"]*s)*np.cos(2*np.pi*q["frequency_exact"]*s), color=INK, lw=4, alpha=.25, label="Exact (friction from the start)")
            for u, c, m in (("fenicsx", MAIN, "FEniCSx"), ("openfoam", ACC, "OpenFOAM")): v = np.array(Q[u][k]["t"]); g = v <= t+1e-9; b.plot(1e3*v[g], np.array(Q[u][k]["h"])[g], color=c, lw=1.7, label=m)
            b.set_xlim(0, 1e3*T); b.set_ylim(-1.1, 1.1); b.set_title(f"Height in the middle / first height. Exact: {q['frequency_paper']:.1f} swings per second", fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]
        P[1].set_xlabel("Milliseconds"); P[0].legend(loc="upper right", ncol=4, frameon=False, fontsize=9); film.add(fig)
    film.close(fig)

def spaghetti():
    from matplotlib.collections import LineCollection
    d = np.load(W+"spaghetti/getfem/fields.npz"); s, T, C = d["s"], d["T"], d["C"].astype(float); K = 1.1; film = Film("spaghetti", "spaghetti", fps=20); fig, (a, b) = plt.subplots(2, 1, figsize=(10.5, 7.4), gridspec_kw=dict(left=.07, right=.97, top=.87, bottom=.09, hspace=.2, height_ratios=(1.25, 1))); fig.text(.02, .94, "Spaghetti breaks once, and the wave of bending breaks it again", fontsize=15); times = np.r_[np.zeros(12), np.geomspace(3e-5, 5e-2, 140)]; x = np.linspace(0, 1, 700)
    for n, t in enumerate(times):
        i = np.searchsorted(T, t); f = 0 if t == 0 or i == 0 else (t-T[i-1])/(T[min(i, len(T)-1)]-T[i-1]); c = C[0] if t == 0 else C[max(i-1, 0)]*(1-f)+C[min(i, len(T)-1)]*f; c = np.interp(x, s, c); h = x[1]-x[0]; ang = K-K*np.cumsum(c[::-1])[::-1]*h; P = np.c_[np.sin(K)/K-np.cumsum(np.cos(ang)[::-1])[::-1]*h, np.cumsum(np.sin(ang)[::-1])[::-1]*h]; a.clear()
        for m in (1, -1): Q = P*[m, 1]; a.add_collection(LineCollection(np.stack([Q[:-1], Q[1:]], 1), array=c[:-1], cmap=HEAT, clim=(.2, 1.5), lw=5, capstyle="round"))
        a.set_xlim(-1.02, 1.02); a.set_ylim(-.04, 1.02); a.set_aspect("equal"); a.axis("off"); a.set_title("Bent until it breaks in the middle" if t == 0 else "The halves spring back. Dark orange: bent more than before", fontsize=11)
        b.clear(); b.axhline(1, color="#8FA0A6", lw=1, ls=(0, (4, 3))); b.axhline(1.428, color=ACC, lw=1.4); b.text(.995, 1.46, "1.43 times: exact peak of the wave", color=ACC, fontsize=10.5, ha="right"); b.text(.995, .74, "bending when it first broke", color="#5c7077", fontsize=10, ha="right"); b.plot(x, c, color=MAIN, lw=2.2); b.set_xlim(0, 1); b.set_ylim(-.1, 2.1); b.set_xlabel("Place along one half, from the break to the hand"); b.set_ylabel("Bending / first bending"); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def perfect_egg():
    d = np.load(W+"perfect_egg/fenicsx/fields.npz"); X, C = d["X"].astype(float), d["cells"]; Q = (("boil", "Boiling water"), ("bath65", "Bath of 65 °C"), ("periodic", "100 and 30 °C in turn"), ("three", "Three baths")); film = Film("perfect_egg", "egg", fps=16); fig = plt.figure(figsize=(11.4, 6.6)); fig.text(.02, .94, "Four ways to cook an egg", fontsize=15); fig.text(.02, .905, "Temperature in °C. Shaded: where the yolk (orange) and the white (blue) are just right", fontsize=10.5); A = [fig.add_axes([.01+.245*i, .46, .235, .36]) for i in range(4)]; B_ = [fig.add_axes([.045+.245*i, .09, .19, .33]) for i in range(4)]; yolk = np.hypot(X[C].mean(1)[:, 0], X[C].mean(1)[:, 1]+1) < 11; top = {k: np.maximum.accumulate(d[k].astype(float), 0) for k, _ in Q}; n = len(d["boil"])
    from matplotlib.collections import PolyCollection
    for i in list(range(0, n))+[n-1]*24:
        for x, b, (k, name) in zip(A, B_, Q):
            j = min(i, len(d[k])-1); T = d[k][j].astype(float); x.clear(); [x.tripcolor(s*X[:, 0], X[:, 1], C, T, cmap=HEAT, vmin=20, vmax=100, shading="gouraud") for s in (1, -1)]; a = np.linspace(0, 2*np.pi, 80); x.plot(11*np.cos(a), 11*np.sin(a)-1, color=INK, lw=1); x.set_xlim(-24, 24); x.set_ylim(-30, 30); x.set_aspect("equal"); x.axis("off"); x.set_title(name, fontsize=11); h = d["h_"+k]; m = h[:, 0] <= j*15+1e-6; b.clear(); b.axhspan(60, 68, color=ACC, alpha=.16, lw=0); b.axhspan(80, 90, color=MAIN, alpha=.14, lw=0); b.plot(h[m, 0]/60, h[m, 1], color=ACC, lw=2.2, label="Yolk"); b.plot(h[m, 0]/60, h[m, 2], color=MAIN, lw=1.6, label="White"); b.set_xlim(0, 32); b.set_ylim(0, 102); b.set_xticks([0, 10, 20, 30]); b.set_xlabel("Minutes", fontsize=9.5); [b.spines[z].set_visible(False) for z in ("top", "right")]
        B_[0].legend(loc="lower right", frameon=False, fontsize=9.5); film.add(fig)
    film.close(fig)

def organ_pipe():
    d = np.load(W+"organ_pipe/fenicsx/fields.npz"); r = J(W+"organ_pipe/fenicsx/pipe.json")["rows"]; X, C = d["X"], d["cells"]; film = Film("organ_pipe", "pipe", fps=20); K = (.5, 1.5, 3.); fig, ax = plt.subplots(3, 1, figsize=(9.6, 8.4), gridspec_kw=dict(left=.01, right=.99, top=.88, bottom=.02, hspace=.2)); fig.text(.02, .95, "Sound leaves a pipe. High tones get out, deep tones turn around", fontsize=15); near = np.where((np.abs(X[C][:, :, 0]).max(1) < 5.95) & (X[C][:, :, 1].max(1) < 2.7))[0]
    for i in range(60):
        for x, k in zip(ax, K):
            q = next(q for q in r if q["k"] == k); p = ((d[f"p{k:g}r"]+1j*d[f"p{k:g}i"])*np.exp(-2j*np.pi*i/60)).real; x.clear(); [x.tripcolor(X[:, 0], s*X[:, 1], C[near], np.sign(p)*np.abs(p)**.7, cmap=BOTH, vmin=-1.3, vmax=1.3, shading="gouraud") for s in (1, -1)]; [x.plot([-4, 0], [s, s], color=INK, lw=3, solid_capstyle="butt") for s in (1, -1)]; x.set_xlim(-4, 5.6); x.set_ylim(-2.4, 2.4); x.set_aspect("equal"); x.axis("off"); x.set_title(f"Wavelength {2*np.pi/k:.1f} radii: {100*q['R']**2:.0f} % of the sound goes back, the pipe seems {q['l']:.2f} radii longer", fontsize=10.5)
        film.add(fig)
    film.close(fig)

def self_heating():
    d = np.load(W+"self_heating/fenicsx/fields.npz"); r = J(W+"self_heating/fenicsx/heap.json"); X, C = d["X"], d["cells"]; film = Film("self_heating", "heap", fps=20); fig = plt.figure(figsize=(11, 5.8)); fig.text(.02, .935, "Two heaps that heat themselves. Only 7 % more size decides which one ignites", fontsize=15); A = [fig.add_axes([.01, .1, .27, .72]), fig.add_axes([.28, .1, .27, .72])]; b = fig.add_axes([.63, .13, .35, .7]); mid = int(np.hypot(*X.T).argmin()); end = d["t2.2"][-1]; F = {k: [np.interp(t, d[f"t{k}"], np.arange(len(d[f"t{k}"]))) for t in np.linspace(0, end, 110)] for k in (1.9, 2.2)}
    for i in list(range(110))+[109]*24:
        t = end*i/109
        for x, k, n in zip(A, (1.9, 2.2), ("Radius 97 % of the limit", "Radius 105 % of the limit")):
            j = F[k][i]; q = d[f"T{k}"]; T = q[int(j)]*(1-j % 1)+q[min(int(j)+1, len(q)-1)]*(j % 1); x.clear()
            for sx in (1, -1):
                for sy in (1, -1): x.tripcolor(sx*X[:, 0], sy*X[:, 1], C, T, cmap=HEAT, vmin=0, vmax=3.2, shading="gouraud")
            x.set_xlim(-1.06, 1.06); x.set_ylim(-1.06, 1.06); x.set_aspect("equal"); x.axis("off"); x.set_title(n, fontsize=11)
        b.clear(); b.axhline(1.386, color=ACC, lw=1.2, ls=(0, (4, 3))); b.text(end*.02, 1.46, "Hottest steady state that can exist", color=ACC, fontsize=10)
        for k, c, n in ((1.9, MAIN, "97 %: settles"), (2.2, ACC, "105 %: ignites")): v = d[f"t{k}"]; m = v <= t+1e-9; b.plot(v[m], d[f"T{k}"][m, mid], color=c, lw=2.6, label=n)
        b.plot(np.array(r["time"]["exact"])*np.ones(2), [0, 5], color=INK, lw=1, ls=":"); b.text(r["time"]["exact"]-.02, 4.7, "Ignition, very\nfine calculation", fontsize=9.5, ha="right", va="top"); b.set_xlim(0, end*1.04); b.set_ylim(0, 5); b.set_xlabel("Time / time that heat needs to cross the radius"); b.set_title("Temperature in the middle (1: reaction runs 2.7 times faster)", fontsize=10); b.legend(loc="upper left", bbox_to_anchor=(0, .9), frameon=False, fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def sand(W, frames, n=4000, seed=1):                         # grains that hop where the plate moves, and stay where it rests
    from scipy.ndimage import zoom, map_coordinates
    r = np.random.default_rng(seed); Z = zoom(W/np.abs(W).max(), 161/len(W), order=3); p = r.random((n, 2)); yield p
    for _ in range(frames-1):
        for _ in range(5): a = np.abs(map_coordinates(Z, p.T*160, order=1)); p = p+r.normal(size=p.shape)*(.03*np.minimum(a, .5)+.0006)[:, None]; p = np.abs(p); p = np.where(p > 1, 2-p, p)
        yield p
def chladni_plate():
    d = np.load(W+"chladni_plate/fenicsx/shapes.npz"); T = J(W+"chladni_plate/fenicsx/chladni.json")["ritz"]["rows"]; K = ("a+_14.1", "s+_23.91", "s+_65.24", "a-_71.12", "s+_122.7", "s-_165.02", "a+_217.07", "s+_300.4"); film = Film("chladni_plate", "sand", fps=10, crf=33); fig, ax = plt.subplots(2, 4, figsize=(11, 6.3), gridspec_kw=dict(left=.02, right=.98, top=.84, bottom=.03, wspace=.08, hspace=.24)); fig.text(.02, .935, "Sand on a ringing plate shows where it stands still", fontsize=15); G = [list(sand(d["ritz_"+k], 40, seed=i)) for i, k in enumerate(K)]
    for i in list(range(40))+[39]*14:
        for x, k, g in zip(ax.ravel(), K, G): w0 = float(k[3:]); w = min((q for q in T if q["shape"] == k[:2]), key=lambda q: abs(q["table"]-w0)); x.clear(); x.set_facecolor(INK); x.plot(*g[i].T, ".", ms=2, color="#FFD9B8", mew=0); x.set_xlim(0, 1); x.set_ylim(0, 1); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([]); x.set_title(f"Tone {w['w']:.1f} (Ritz by hand, 1909: {w0:.1f})", fontsize=9.5)
        film.add(fig)
    film.close(fig)

def paste_box():
    d = np.load(W+"paste_box/fenicsx/fields.npz"); J_ = J(W+"paste_box/fenicsx/box.json")["runs"]; T = np.array([[float(v) for v in l.split(",")] for l in open(R+"/benchmarks/paste_box/data/speed.csv") if l[0] in "0123456789"]); bn, U, S, G = d["bn"], d["u"], np.abs(d["psi"]), d["rate"]; film = Film("paste_box", "paste", fps=12); fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.8), gridspec_kw=dict(left=.02, right=.97, top=.84, bottom=.13, wspace=.14)); fig.text(.02, .935, "A lid slides over a box of paste. The stiffer the paste, the less of it moves", fontsize=15); c = np.linspace(.002, .998, 200)
    for i in list(range(1, len(bn)))+[len(bn)-1]*16:
        s = np.hypot(U[i, ..., 0], U[i, ..., 1]); tau = G[i]+bn[i]*(1-np.exp(-400*G[i])); rest = tau < bn[i]; a.clear(); a.imshow(np.sqrt(s), origin="lower", extent=(0, 1, 0, 1), cmap=WATER, vmin=0, vmax=1, interpolation="bilinear"); a.imshow(np.ma.masked_where(~rest, np.ones_like(s)), origin="lower", extent=(0, 1, 0, 1), cmap=LSC.from_list("r", [ACC, ACC]), alpha=.42, interpolation="nearest"); a.contour(c, c, S[i], levels=np.linspace(0, S[i].max(), 9)[1:-1], colors=INK, linewidths=.8); a.annotate("", (.75, 1.035), (.25, 1.035), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2), annotation_clip=False); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([]); a.set_xlabel(f"Yield stress number {bn[i]:.3g}. Orange: not flowing. Lines: path of the paste", fontsize=10.5)
        b.clear(); q = J_[f"{bn[i]:g}"]; b.axvline(0, color="#C5D2D5", lw=1); b.plot(q["u"], q["y"], color=MAIN, lw=2.4, label="Calculated")
        for k, m in ((2, "o"), (50, "s")): t = T[T[:, 0] == k]; on = abs(np.log(bn[i]/k)) < .08; b.plot(t[:, 2], t[:, 1], m, mfc=ACC if on else "none", mec=ACC, ms=5, alpha=1 if on else .45, label=f"Published, number {k}")
        b.set_xlim(-.25, 1.02); b.set_ylim(0, 1); b.set_xlabel("Speed / speed of the lid"); b.set_ylabel("Height in the middle of the box"); b.legend(loc="lower right", frameon=False, fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def crease_soft_block():
    d = np.load(W+"crease_soft_block/fenicsx/fields.npz"); s, T, P, Z, C = d["state"], d["T"], d["P"], np.nan_to_num(d["size"].astype(float)), d["cells"]; count = np.maximum(np.bincount(T.ravel(), minlength=P.shape[1]), 1); film = Film("crease_soft_block", "crease", fps=16); fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw=dict(left=.02, right=.98, top=.84, bottom=.13, wspace=.2, width_ratios=(1.25, 1))); fig.text(.02, .935, "Squeeze a soft block, and its surface folds into a crease", fontsize=15); A = next(i for i, q in enumerate(s) if q[1] > 1-1e-9); top = np.where(np.isclose(P[0][:, 1], P[0][:, 1].max(), atol=1e-6))[0]; order = [v for v in top if P[A][v, 0] < 1e-7]; near = np.where((P[A][T].min(axis=1)[:, 0] < .3) & (P[A][T].max(axis=1)[:, 1] > -.05))[0]; fr = list(range(0, len(s)))+[len(s)-1]*24
    for i in fr:
        e, c, g = s[i]; y = P[i][:, 1].max(); q = P[i]-[0, y]; v = np.bincount(T.ravel(), Z[i][C].ravel(), P.shape[1])/count; a.clear(); [a.tripcolor(f*q[:, 0], q[:, 1], T[near], v, cmap=HEAT, vmin=0, vmax=2., shading="gouraud") for f in (1, -1)]; a.plot([0, 0], [q[order, 1].min(), q[order, 1].max()], color=INK, lw=1.6) if c > 1-1e-9 else None; a.set_xlim(-.16, .16); a.set_ylim(-.2, .03); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(f"Close to the crease, at {100*e:.1f} % compression (orange: strongly strained)", fontsize=10); [z.set_visible(False) for z in a.spines.values()]
        k = [j for j in range(A, i+1)]; b.clear(); b.axhline(0, color="#C5D2D5", lw=1); b.axvline(35, color=ACC, lw=6, alpha=.35); b.text(34.8, -.19, "Rubber creases\nat about 35 %", color=ACC, fontsize=10, ha="right"); b.axvline(45.6, color=INK, lw=1.2, ls=(0, (4, 3))); b.text(45.2, .13, "Classic theory:\n46 %", fontsize=10, ha="right"); b.plot(100*s[k, 0], s[k, 2], color=MAIN, lw=2.4); b.plot(100*s[k[-1:], 0], s[k[-1:], 2], "o", color=MAIN, ms=8); b.set_xlim(29, 47); b.set_ylim(-.22, .2); b.set_xlabel("Compression, %"); b.set_title("What the crease costs (above zero) or sets free: energy", fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def plate_eddy_team7():
    w = W+"plate_eddy_team7/fenicsx/"; J_ = np.load(w+"fields.npz")["J"][..., :2]/1e6; r = J(w+"team7.json")["B72_50"]; M = np.array([[float(v) for v in l.split(",")[2:]] for l in open(R+"/benchmarks/plate_eddy_team7/data/measured.csv") if l.startswith("B,72")]); film = Film("plate_eddy_team7", "swirl", fps=20); fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw=dict(left=.02, right=.98, top=.84, bottom=.13, wspace=.14)); fig.text(.02, .935, "Currents in a metal plate find their way around a hole, 50 times per second", fontsize=15); x = np.linspace(1, 293, 98); q = slice(3, None, 7); ang = np.linspace(0, 2*np.pi, 49)
    hole = (x[None] > 18) & (x[None] < 126) & (x[:, None] > 18) & (x[:, None] < 126)
    ring = lambda s, k: np.vstack([np.c_[cx+k*np.cos(np.linspace(t, t+np.pi/2, 12)), cy+k*np.sin(np.linspace(t, t+np.pi/2, 12))] for cx, cy, t in ((244, 150, 0), (144, 150, np.pi/2), (144, 50, np.pi), (244, 50, 1.5*np.pi))]+[[[244+k, 150]]])
    for p in np.linspace(0, 2*np.pi, 80, endpoint=False):
        v = (J_*np.exp(1j*p)).real; s = np.ma.masked_where(hole, np.hypot(v[..., 0], v[..., 1])); a.clear(); a.imshow(s, origin="lower", extent=(0, 294, 0, 294), cmap=HEAT, vmin=0, vmax=1.6, interpolation="bilinear"); a.quiver(x[q], x[q], np.where(hole, np.nan, v[..., 0])[q, q], np.where(hole, np.nan, v[..., 1])[q, q], color=INK, scale=22, width=.0045)
        for k in (25, 50): a.plot(*ring(0, k).T, color=MAIN, lw=1.6)
        a.set_xlim(-6, 300); a.set_ylim(-6, 300); a.set_xticks([]); a.set_yticks([]); a.set_title("Current on the top of the plate (orange: strong). Blue: the coil above it", fontsize=10); [z.set_visible(False) for z in a.spines.values()]; f = lambda u, z: np.array(u)*np.cos(p)+np.array(z)*np.sin(p)
        b.clear(); b.axhline(0, color="#C5D2D5", lw=1); b.plot(r["line"]["x"], f(r["line"]["re"], r["line"]["im"]), color=MAIN, lw=2.2, label="Calculated (FEniCSx)"); b.plot(M[:, 0], f(M[:, 1], M[:, 2]), "o", color=ACC, ms=6, label="Measured"); b.set_xlim(0, 288); b.set_ylim(-95, 95); b.set_xlabel("Place across the plate, mm"); b.set_title("Upright magnetic field above the plate, 0.0001 T", fontsize=10); b.legend(loc="lower left", frameon=False, fontsize=10); [b.spines[z].set_visible(False) for z in ("top", "right")]; film.add(fig)
    film.close(fig)

def glass_wavy_crack():
    w = W+"glass_wavy_crack/fenicsx/"; Q = ("8.44", "9.52"); D = {q: dict(np.load(f"{w}fields_{q}.npz")) for q in Q}; P = {q: np.array(J(f"{w}{q}.json")["path"]) for q in Q}; film = Film("glass_wavy_crack", "snake", fps=20); fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.6), gridspec_kw=dict(left=.02, right=.98, top=.85, bottom=.08, hspace=.18)); fig.text(.02, .945, "Hot glass is lowered into cold water, and a crack snakes after it", fontsize=15); end = min(D[q]["state"][-1, 0] for q in Q); xs = np.linspace(2.2, end, 150)
    for a in np.r_[xs, np.full(24, end)]:
        for x, q in zip(ax, Q):
            s = D[q]["state"]; i = min(int(np.searchsorted(s[:, 0], a)), len(s)-1); tip, front = s[i, 0], s[i, 2]; p = P[q]; p = p[p[:, 0] <= tip+1e-9]; x.clear(); x.imshow(np.clip(D[q]["tension"][i].astype(float), 0, None), origin="lower", extent=(1.5, 7, -1, 1), cmap=HEAT, vmin=0, vmax=.45, interpolation="bilinear", aspect="equal"); x.axvspan(1.5, front, color=MAIN, alpha=.28, lw=0); x.axvline(front, color=MAIN, lw=1.5); x.plot(np.r_[1.5, p[:, 0]], np.r_[p[0, 1], p[:, 1]], color=INK, lw=2.2, solid_capstyle="round"); x.set_xlim(1.5, end+.7); x.set_ylim(-1, 1); x.set_xticks([]); x.set_yticks([]); x.set_title(f"Toughness 1/{q}", fontsize=11); [k.set_visible(False) for k in x.spines.values()]
        ax[1].text(1.5, -1.17, "Blue: under water. Orange: tension in the glass. Black: the crack.", fontsize=10, va="center"); film.add(fig)
    film.close(fig)

def crack_holes():
    w = W+"crack_holes/fenicsx/"; r = J(w+"paths.json"); M = J(R+"/benchmarks/crack_holes/data/measured.json"); N = (("middle", "Notch 6 inches from the middle"), ("around", "5 inches"), ("lower", "4.75 inches")); F = {k: np.load(f"{w}fields_{k}.npz")["tension"].astype(float) for k, _ in N}; film = Film("crack_holes", "holes", fps=12); fig, ax = plt.subplots(1, 3, figsize=(10.5, 6.4), gridspec_kw=dict(left=.02, right=.98, top=.86, bottom=.09, wspace=.04)); fig.text(.02, .945, "Three notches in a bent acrylic beam: which hole will the crack find?", fontsize=15); n = max(len(f) for f in F.values())
    for i in range(0, n+14):
        for x, (k, t) in zip(ax, N):
            f = F[k]; j = min(i, len(f)-1); P = np.array(r[k]["path"])[:j+(3 if j == len(f)-1 else 2)]; m = np.array(M[k]); x.clear(); x.set_facecolor("white"); x.imshow(np.sqrt(np.clip(f[j], 0, None)), origin="lower", extent=(3, 8, 0, 8), cmap=HEAT, vmin=0, vmax=.75, interpolation="bilinear", aspect="equal"); [x.add_patch(plt.Circle((6, y), .25, fc="white", ec="#4A5F66", lw=1, zorder=3)) for y in (2.75, 4.75, 6.75)]
            x.plot(m[:, 0], m[:, 1], color=MAIN, lw=7, alpha=.45, solid_capstyle="round", zorder=2, label="Measured"); x.plot(P[:, 0], P[:, 1], color=INK, lw=2, zorder=4, label="Calculated"); x.set_xlim(3, 8); x.set_ylim(0, 8); x.set_xticks([]); x.set_yticks([]); x.set_title(t, fontsize=11); [s.set_visible(False) for s in x.spines.values()]
        ax[0].legend(loc="lower center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=10); film.add(fig)
    film.close(fig)

def wave_bar():
    w = W+"wave_bar/"; m = {k: J(w+f) for k, f in (("FEniCSx", "fenicsx/wave.json"), ("code_aster", "code_aster/wave.json"), ("CalculiX", "calculix/wave_CAX8.json"))}; T = m["FEniCSx"]["half_exact"]/1.5*1e-6; film = Film("wave_bar", "wave", fps=20); fig = plt.figure(figsize=(8, 5.2)); z = np.linspace(0, 1, 300)
    def path(z, t, c=1.): s = lambda q: np.clip(q, 0, None); t = np.asarray(t)*c; return s(t-z)+s(t-2+z)-s(t-2-z)-s(t-4+z)          # exact, in units of speed x time of flight, until t = 4
    A, x = fig.add_axes([.06, .62, .9, .26]), fig.add_axes([.1, .12, .86, .4]); fig.text(.03, .94, "The foot of a steel bar is pushed. When does the other end notice?", fontsize=13); fig.text(.03, .895, "Colour is the speed: pale at rest, orange as fast as the foot, red twice as fast", fontsize=9, color="#4A5F66")
    for t in np.linspace(0, 3.35, 110):
        A.clear(); x.clear()
        for y, c, n in ((.6, 1., "The bar. White lines move with the steel"),):
            u = path(z, t, c)/c; q = z+.09*u; v = (path(z, t+1e-3, c)-path(z, t-1e-3, c))/2e-3/c; A.pcolormesh(np.vstack([q, q]), np.vstack([y+0*q, y+.62+0*q]), np.vstack([v, v]), cmap=HEAT, vmin=0, vmax=2, shading="gouraud"); A.text(0, y+.7, n, fontsize=9.5, color=INK); [A.plot([q[i], q[i]], [y, y+.62], color="white", lw=.6) for i in range(0, 300, 15)]
        A.set_xlim(-.02, 1.4); A.set_ylim(-.1, 2.2); A.axis("off"); g = np.linspace(0, 3.4, 300); x.plot(g, 2*np.clip(g-1, 0, 2), color=ACC, lw=7, alpha=.35, label="Exact")
        for (n, d), (s, c) in zip(m.items(), (("-", MAIN), ("o", INK), ("x", INK), ("--", "#C93F12"))): q, u = np.array(d["t"])/T, np.array(d["u"])/T; i = q <= t+1e-9; e = 9 if s in "ox" else 1; x.plot(q[i][::e], u[i][::e], s, color=c, ms=5, mfc="none", lw=2, label=n)
        x.set_xlim(0, 3.4); x.set_ylim(-.15, 4.4); x.set_xlabel("Time / time of flight of the wave"); x.set_ylabel("Path of the free end"); x.legend(loc="upper left", fontsize=8.5, frameon=False); film.add(fig)
    film.close(fig)

def flag_heat():
    from matplotlib.tri import Triangulation as Tr
    w = W+"flag_heat/"; D, r, g = {k: np.load(f"{w}fenicsx/fields_{k}.npz") for k in ("flag", "plate", "cylinder", "channel")}, {k: J(f"{w}fenicsx/{k}.json") for k in ("flag", "plate", "cylinder", "channel")}, J(w+"getfem/flag.json"); film = Film("flag_heat", "flagheat", fps=12); N = dict(flag="Flapping flag", plate="Stiff plate", cylinder="Bare cylinder", channel="Empty channel"); col = dict(flag=ACC, plate=MAIN, cylinder="#7DB6BC", channel="#7B5EA7")
    fig, ax = plt.subplots(5, 1, figsize=(11, 8.4), gridspec_kw=dict(left=.07, right=.98, top=.93, bottom=.08, hspace=.3, height_ratios=[1, 1, 1, 1, 1.5])); fig.text(.02, .965, "Cold liquid between hot walls: who stirs best?", fontsize=15); loop = None
    for i, z in enumerate(D["flag"]["shots"][:52]):
        for x, k in zip(ax, N):
            d = D[k]; X, S = d["x"], d["shots"]; n = len(X); q = S[min(i, len(S)-1)]; u, T = q[1+2*n:1+4*n].reshape(-1, 2), q[1+4*n:]; x.clear(); Y = X+u; x.tripcolor(Tr(Y[:, 0], Y[:, 1], d["tri"]), T, cmap=HEAT, vmin=0, vmax=1, shading="gouraud", rasterized=True); x.set_xlim(0, 3); x.set_ylim(0, .41); x.set_aspect("equal"); x.axis("off"); x.set_title(f"{N[k]}: heat transfer {r[k]['nusselt']:.1f}, pumping effort {r[k]['pumping']:.1f}", fontsize=11)
            if k != "channel": x.add_patch(plt.Circle((.2, .2), .05, color="#4A5F66", zorder=3))
            if k in ("flag", "plate"): e = [np.where((X[:, 0] > .245) & (X[:, 0] < .6+1e-6) & (np.abs(X[:, 1]-y) < 1e-6))[0] for y in (.19, .21)]; P = np.vstack([Y[e[0][np.argsort(X[e[0], 0])]], Y[e[1][np.argsort(-X[e[1], 0])]]]); x.fill(P[:, 0], P[:, 1], color="#4A5F66", zorder=3)
        x = ax[4]
        if i == 0:
            for k in N: x.plot(r[k]["x"], r[k]["local"], color=col[k], lw=2, label=N[k]+", FEniCSx")
            x.plot(g["x"][::4], g["local"][::4], "o", mfc="none", color=INK, ms=4, label="Flapping flag, GetFEM"); x.set_xlim(0, 41); x.set_ylim(0, 45); x.set_xlabel("Distance / cylinder diameter"); x.set_ylabel("Local heat transfer (Nusselt)"); x.legend(fontsize=9, ncol=2)
        film.add(fig)
    film.close(fig)


ALL = {f.__name__: f for f in (stretched_sheet, peristalsis, squeeze_flow, lid_cavity, silo_mankoc2007, soap_film, swirl_decay, dented_ball, yoshimura_core, falling_slinky, bridge_snaps, ketchup_bostwick, sinking_sphere, taylor_couette, flipping_handle, steel_team13, honey_spreading, capillary_wave, spaghetti, perfect_egg, organ_pipe, self_heating, chladni_plate, paste_box, crease_soft_block, plate_eddy_team7, glass_wavy_crack, crack_holes, wave_bar, flag_heat, convection_magnetic, ringing_beam, benard_marangoni, mhd_duct, piezo_bimorph, microwave_food, drop_electric_field, grain_column, duct_flow, cylinder_3d, fatigue_virkler1979, rubber_balloon, drying_banana, crack_wet_gel, reaction_front, radiation_fin, magnet_wire, drying_slice, dambreak_martin1952, bubble_bhaga1981, sloshing_tank, copper_bar_impact, roof_scordelis, plate_vibration_buckling, strip_elastica, tube_plastic_thermal, crack_centre, impact_wilkins1973, cavity_resonance, eddy_current_bar, pores_sangani1982, viscoelastic_cylinder, flag_steady, coupled_heat, beam_bending, soft_contact_friction, melting_wax, foam_drainage, foam_rising_yazhgur2016, crack_kalthoff2000, bubble_raft, step_driver1985, channel_moser1999, creep_tube, contact_hertz, blast_sedov, rubber_rivlin, porous_mandel, channel_dns, bree_ratchet, paste_pipe, crack_injected, sound_cylinder, crack_porous, bubble_two_tools, thread_anna2001)}
ALL.update(crack_kalthoff2000=lambda f=crack_kalthoff2000: (f(), crack_two_tools()))
ALL.update(melting_wax=lambda f=melting_wax: (f(), melting_two_tools()))
ALL.update(viscoelastic_cylinder=lambda f=viscoelastic_cylinder: (f(), viscoelastic_drag()))
ALL.update(flag_steady=lambda f=flag_steady: (f(), flag_coupled()))
ALL.update(cylinder_vortices=lambda: (own("cylinder_vortices", "fenicsx", "cylinder_cylinder", "vortices")(), cylinder_two_tools()), flag_flapping=own("flag_flapping", "fenicsx", "flag_fsi2_neo", "flag"), bubble_hysing2009=own("bubble_hysing2009", "fenicsx", "bubble_bubble", "bubble"), convection_cavity=own("convection_cavity", "fenicsx", "cavity_cavity", "convection"))
ALL.update(flag_flapping=lambda f=ALL["flag_flapping"]: (f(), flag_two_tools()))
if __name__ == "__main__":
    bad = False
    for c in sys.argv[1:] or ALL:
        try: ALL[c](); print(c, [f"{os.path.basename(f)}: "+", ".join(f"{e} {os.path.getsize(f+'.'+e)//1024}k" for e in ("mp4", "gif", "png") if os.path.exists(f+"."+e)) for f in DONE], flush=True)
        except Exception as e: bad = True; print("FAILED", c, type(e).__name__, str(e)[:200], flush=True)
        DONE.clear(); plt.close("all")
    sys.exit(bad)
