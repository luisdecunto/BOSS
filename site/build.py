"""Writes the data of the website: site/data/ (numbers, fields) and site/clips/ (smaller copies of the videos, not in git).
python site/build.py [part ...]      parts: cases wall clips pillar finding dam vortices bars balloon crack raft (none given: all)
"cases" and "clips" need only the repository, the others the fields of the last runs in work/. Needs numpy, scipy, matplotlib, pillow, pyyaml and ffmpeg.
The page itself is index.html, style.css and app.js."""
import glob, json, os, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
S = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(S); W, D = R+"/work/", S+"/data/"; sys.path.insert(0, R); os.makedirs(D, exist_ok=True); os.makedirs(S+"/clips", exist_ok=True)
J = lambda f: json.load(open(f)); dump = lambda o, f: json.dump(o, open(D+f, "w"), separators=(",", ":"), ensure_ascii=False); u8 = lambda a: (np.clip(a, 0, 1)*255+.5).astype("u1")
rnd = lambda a, n=4: [float(f"{x:.{n}g}") for x in np.ravel(a)]
def sheet(frames, cols, name, q=86):                        # frames (n, h, w) in 0..1, first row at the bottom, to one picture; frame 0 at the top left
    n, h, w = frames.shape; rows = -(-n//cols); a = np.zeros((rows*h, cols*w), "u1")
    for i, f in enumerate(frames): r, c = divmod(i, cols); a[r*h:r*h+h, c*w:c*w+w] = u8(f[::-1])
    Image.fromarray(a).save(D+name, quality=q, method=5); return dict(n=n, cols=cols, rows=rows, w=w, h=h)
def video(f):
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,nb_frames", "-of", "json", f], capture_output=True, text=True).stdout)["streams"][0]; return p["width"], p["height"], int(p.get("nb_frames", 1))


# one picture section per benchmark: file, x, y, width, height in a frame that is scaled to fit 600 x 400; then the part of the video that is used
TILE = """beam_bending beam 108 38 378 252|blast_sedov blast 24 58 259 173 .1 1|bree_ratchet ratchet 31 60 145 97|bubble_bhaga1981 bubbles 5 33 473 315 0 .7|bubble_hysing2009 bubble 28 145 169 113 .35 1|bubble_raft raft 2 145 295 197 .25 .9|cavity_resonance resonances 408 210 183 122
channel_moser1999 dns 2 215 262 174|contact_hertz hertz 340 60 240 160|convection_cavity convection 2 50 171 114|copper_bar_impact bar 84 257 162 108 0 .85|coupled_heat coupled 2 37 387 258|crack_centre crack 246 108 272 181|crack_injected gelatin 16 84 246 164 .1 .8
crack_kalthoff2000 crack 417 70 112 75 .3 .88|crack_porous porous 57 33 160 107|crack_wet_gel gel 60 38 182 121|creep_tube creep 3 60 215 143|cylinder_3d flow 40 58 330 220|cylinder_vortices two_tools 40 26 152 101|dambreak_martin1952 dambreak 16 181 168 112 0 .7|drying_banana banana 24 68 77 51 0 .7
drying_slice drying 96 182 120 80|duct_flow duct 14 78 130 87|eddy_current_bar induction 3 92 318 212|fatigue_virkler1979 fatigue 60 100 150 100|grain_column grains 208 24 180 120 0 .5|flag_flapping two_tools 46 36 181 121|flag_steady flag_steady 2 26 210 140|foam_drainage drainage 49 90 128 85 .25 .75|foam_rising_yazhgur2016 rising 30 190 172 115|impact_wilkins1973 impact 35 85 255 170 0 .75
magnet_wire pull 204 85 174 116|melting_wax melting 23 90 217 145 0 .9|paste_pipe paste 10 50 173 115 0 .7|plate_vibration_buckling plate 235 225 140 93|pores_sangani1982 pores 267 56 128 85|porous_mandel mandel 20 40 180 120|radiation_fin radiation 95 165 96 64|reaction_front front 110 176 135 91
roof_scordelis roof 110 72 356 237|rubber_balloon balloon 2 95 236 157 0 .9|rubber_rivlin rubber 30 250 175 117|sloshing_tank sloshing 43 60 236 157|soft_contact_friction contact 100 50 297 198|sound_cylinder sound 33 40 230 153|step_driver1985 step 38 60 160 107|strip_elastica strip 40 90 330 220
thread_anna2001 threads 5 55 205 137 0 .8|tube_plastic_thermal tube 40 30 250 167|viscoelastic_cylinder viscoelastic 60 28 297 198|mhd_duct metal 36 240 150 100|ringing_beam ring 215 45 180 120|piezo_bimorph strip 28 62 262 175|microwave_food microwave 224 255 156 104|drop_electric_field drop 20 100 270 180|benard_marangoni cells 350 60 230 153|convection_magnetic magnet 410 100 176 117|flag_heat flagheat 100 29 72 48|wave_bar wave 330 186 236 157|crack_holes holes 215 150 150 100|glass_wavy_crack snake 300 230 240 160|plate_eddy_team7 swirl 60 150 330 220|crease_soft_block crease 100 190 210 140|chladni_plate sand 160 230 147 98|paste_box paste 40 60 270 180|self_heating heap 160 110 165 110|organ_pipe pipe 165 215 260 173|perfect_egg egg 296 55 165 110|spaghetti spaghetti 150 60 300 200 .5 1|capillary_wave wave 5 55 160 107 0 .3|honey_spreading honey 55 110 225 150|steel_team13 sheets 5 30 255 170|flipping_handle flip 40 45 270 180|taylor_couette rings 20 60 240 160|sinking_sphere sink 10 40 240 160|ketchup_bostwick channel 30 60 240 160|bridge_snaps snap 20 40 270 180|falling_slinky fall 20 30 240 160|yoshimura_core diamonds 5 45 250 167|dented_ball dent 10 45 250 167|swirl_decay swirls 20 40 270 180|soap_film film 20 40 270 180|silo_mankoc2007 silo 20 60 270 180|lid_cavity cavity 20 60 270 180|squeeze_flow squeeze 20 60 270 180|peristalsis wave 20 60 270 180|stretched_sheet sheet 20 60 270 180""".replace("\n", "|").split("|")
TILE = {t.split()[0]: t.split()[1:] for t in TILE}
MAIN = dict(crack_kalthoff2000="crack", cylinder_vortices="two_tools", flag_flapping="two_tools", bubble_bhaga1981="bubbles", melting_wax="melting", viscoelastic_cylinder="viscoelastic")


def cases():
    import bloss
    bib = {m[1]: dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", m[2], re.M)) for m in re.finditer(r"@\w+\{(\w+),(.*?)\n\}", open(R+"/report/references.bib").read(), re.S)}; clean = lambda s: re.sub(r"[{}]", "", s).replace("\\_", "_").replace("--", "–").replace(r"\&", "&").replace(r"\%", "%")
    def ref(k): b = bib[k]; a = [x.split(",")[0].strip() for x in clean(b["author"]).split(" and ")]; return dict(who=(a[0] if len(a) == 1 else " and ".join(a) if len(a) == 2 else a[0]+" et al.")+(f" ({b['year']})" if "year" in b else ""), title=clean(b["title"]), where=clean(b.get("journal", b.get("booktitle", b.get("publisher", b.get("institution", ""))))), doi=b.get("doi", ""), url=b.get("url", ""))
    from importlib import util; g = open(R+"/media/gallery.py").read(); order = re.search(r'ORDER = "(.*?)"', g)[1].split(); out = []
    for c in sorted(bloss.cases(), key=lambda c: order.index(c)):
        y = bloss.load(c); q = []
        if not all("kind" in bloss.evaluate(y, k) for k in y["checks"]): print(c, "is not finished yet, left out"); continue
        for k in y["checks"]:
            e = bloss.evaluate(y, k); q.append(dict(q=k["quantity"], tool=k["tool"], v=None if "error" in k else e["value"], ref=None if "error" in k else e["reference"], d=e["diff"], ok=e["ok"], kind=e["kind"], src=str(k["source"]), **{n: [g_["moves"], g_["grid"]] for n, l in (("co", "coarser"), ("fi", "finer")) if (g_ := bloss.moved(y, k, l))}))
        m = f"{R}/benchmarks/{c}/media/"; name = MAIN.get(c, TILE[c][0]); names = [name]+sorted({os.path.splitext(f)[0] for f in os.listdir(m)}-{name})
        out.append(dict(id=c, title=y["title"], area=y["area"], fields=y["fields"], topics=y["topics"], about=y["about"], kind=y["compared_with"], refs=[ref(k) for k in y["references"]], tools={t: v["cost"] for t, v in y["runs"].items()}, runs={t: dict(n=(z := bloss.size(c, t) or (None, ""))[0], u=z[1], **({"s": w["wall"], "gb": w.get("memory"), "cores": w.get("cores", max(1, round(w.get("cpu", 0)/w["wall"]))), "about": w.get("about", False)} if "wall" in (w := bloss.cost(c, t) or {}) else {})) for t in y["runs"]}, trade={t: [[q_["wall"], (q_["size"] or [None])[0], q_["error"], q_["level"]] for q_ in v] for t, v in bloss.tradeoff(c).items()}, checks=q, failures=y.get("failures", []), notes=y.get("notes", []), media=[dict(f=f"{c}-{n}", video=os.path.exists(m+n+".mp4")) for n in names]))
    dump(out, "cases.json"); print("cases", len(out), "checks", sum(len(c["checks"]) for c in out), "outside", sum(not q["ok"] for c in out for q in c["checks"]), "failures", sum(len(c["failures"]) for c in out), "pictures", sum(len(c["media"]) for c in out))
def finding():                                               # turbulent channel before and after the repair of OpenFOAM
    r = f"{R}/benchmarks/channel_moser1999/"; o, n = (json.load(open(r+f"openfoam/results/{f}.json"))["dns"] for f in ("channel_delivered", "channel")); M = np.loadtxt(r+"data/chan180.means"); i = np.unique(np.geomspace(5, len(M)-1, 22).astype(int)); q = lambda v: [float(f"{x:.4g}") for x in v]; y = np.array(n["y"])*178.12; k = y >= 1; assert np.allclose(o["y"], n["y"], atol=1e-4); dump(dict(y=q(y[k]), delivered=q(np.array(o["u"])[k]), repaired=q(np.array(n["u"])[k]), py=q(M[i, 1]), pu=q(M[i, 2])), "finding.json")
def clips():
    P = []
    for f in sorted(glob.glob(R+"/benchmarks/*/media/*.png")):
        c, n = f.split("/")[-3], os.path.basename(f)[:-4]; o = f"{S}/clips/{c}-{n}"; im = Image.open(f).convert("RGB"); im.thumbnail((1280, 1280), Image.LANCZOS)
        if os.path.exists(f[:-4]+".mp4"): subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", f[:-4]+".mp4", "-vf", "scale='min(1280,iw)':-2:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "25", "-preset", "medium", "-movflags", "+faststart", "-an", o+".mp4"], check=True)
        im.save(o+".webp", quality=84)
def wall(tw=240, th=160, cols=8, n=150):                    # all benchmarks in one video, each at its own place and starting at its own moment
    ids = [c["id"] for c in J(D+"cases.json")]; rows = -(-(len(ids)+1)//cols); film = np.full((n, rows*th, cols*tw, 3), 255, "u1"); still = np.full(film[0].shape, 255, "u1")
    for i, c in enumerate(ids):
        name, x, y, w, h = TILE[c][0], *map(float, TILE[c][1:5]); a, b = map(float, TILE[c][5:7]) if len(TILE[c]) > 5 else (0, 1); f = f"{R}/benchmarks/{c}/media/{name}"; vid = os.path.exists(f+".mp4"); f += ".mp4" if vid else ".png"; W_, H_, N = video(f); s = min(600/W_, 400/H_); vf = f"crop={w/s:.0f}:{h/s:.0f}:{x/s:.0f}:{y/s:.0f},scale={tw}:{th}:flags=lanczos"
        q = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout, "u1").reshape(-1, th, tw, 3); q = q[int(a*len(q)):max(int(b*len(q)), 1)]; r, k = divmod(i, cols); o = (i*37) % n; hold = 14; still[r*th:r*th+th, k*tw:k*tw+tw] = q[int(.72*(len(q)-1))]
        for j in range(n):                                   # plays once per loop, stands still for a moment, then fades to its start
            z = min(j/(n-1-2*hold), 1)*(len(q)-1); p = q[int(round(z))].astype("f4"); e = max(0, (j-(n-hold))/hold); p = p*(1-e)+q[0]*e; film[(j+o) % n, r*th:r*th+th, k*tw:k*tw+tw] = p.astype("u1")
    k = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cols*tw}x{rows*th}", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "slow", "-g", "30", "-movflags", "+faststart", D+"wall.mp4"], stdin=subprocess.PIPE); k.stdin.write(film.tobytes()); k.stdin.close(); assert k.wait() == 0; Image.fromarray(still).save(D+"wall.webp", quality=84); dump(dict(cols=cols, rows=rows, ids=ids), "wall.json")


def pillar(L=1.25, w=600):                                   # flow past a pillar with more and more cells: whirls (colour), and coarse speeds for the drifting dots
    import base64; from matplotlib import colormaps, colors; from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator; from scipy.spatial import Delaunay
    H, r, c = .41, .05, .2; h = round(w*H/L); K = W+"pillar/"; cmap = colors.LinearSegmentedColormap.from_list("b", [[.04, .227, .278], [.043, .431, .498], [.49, .714, .737], [.957, .969, .969], [1, .753, .541], [1, .478, .239], [.722, .216, .05]]); runs, tiles = [], []; lim = 25; nx, ny = 50, 17
    field = lambda f, vec: np.array(re.findall(r"\((\S+) (\S+) (\S+)\)", re.search(r"internalField.*?\n\(\n(.*?)\n\)\s*;", open(f).read(), re.S)[1]), float)
    def corners(n):                                          # the grid of make.py: four blocks around the pillar, one for the wake; cells in the order of OpenFOAM
        m, k = round(1.6*n), 3*n; g = (1-(1/20)**(np.arange(m+1)/(m-1)))/(1-(1/20)**(m/(m-1))); s = np.linspace(0, 1, n+1); C = [(0, 0), (H, 0), (H, H), (0, H)]; B = []
        for i in range(4): a, b = np.array(C[i]), np.array(C[(i+1) % 4]); E = a+(b-a)*s[:, None]; th = -3*np.pi/4+i*np.pi/2+s*np.pi/2; I = c+r*np.c_[np.cos(th), np.sin(th)]; B.append(E[None]+(I-E)[None]*g[:, None, None])
        v = 2**(np.arange(k+1)/(k-1)); x = H+(2.2-H)*(v-1)/(v[-1]-1); B.append(np.stack(np.meshgrid(x, H*s), -1)); return np.vstack([np.stack([b[:-1, :-1], b[:-1, 1:], b[1:, 1:], b[1:, :-1]], 2).reshape(-1, 4, 2) for b in B])
    for n, d in [(6, "linear_6"), (8, "linear_8"), (10, "linear_10"), (12, "linear_12"), (16, "linear_16"), (20, "linear_20"), (28, "linear_28"), (48, "../cylinder_vortices/openfoam/grid48")]:
        if not os.path.isdir(K+d): print("missing", d); continue
        F = []
        for f in glob.glob(K+d+"/postProcessing/forces/*/coefficient*.dat"): nm = [l for l in open(f) if l.startswith("# Time")][0][1:].split(); F.append(np.loadtxt(f)[:, [nm.index(k) for k in ("Time", "Cl")]])
        F = np.vstack(F); F = F[np.argsort(F[:, 0])]; end = F[-1, 0]; q = F[F[:, 0] > end-1.4]; lift = max(q[:, 1].max(), 0); Q = corners(n); X = Q.mean(1); T = sorted((float(a), a) for a in os.listdir(K+d) if re.fullmatch(r"[\d.]+", a) and end-1.4 < float(a) and os.path.exists(f"{K}{d}/{a}/vorticity")); shed = np.ptp(q[:, 1])/2 > .02
        if shed: o = q[:, 1]-(q[:, 1].max()+q[:, 1].min())/2; i = np.where((o[:-1] < 0) & (o[1:] >= 0))[0]; up = q[i, 0]-o[i]*(q[i+1, 0]-q[i, 0])/(o[i+1]-o[i]); P = np.diff(up).mean(); nf = 20 if n == 48 else 12
        else: P, nf, T = 0, 1, T[-1:]
        V, U = (np.array([field(f"{K}{d}/{a}/{k}", 1) for _, a in T]) for k in ("vorticity", "U")); V, U = V[:, :, 2], U[:, :, :2]
        if shed:                                             # sort the stored moments by their phase, then take evenly spaced ones
            ph = np.array([((t-up[0])/P) % 1 for t, _ in T]); j = np.argsort(ph); ph = np.r_[ph[j][-1]-1, ph[j], ph[j][0]+1]; z = np.arange(nf)/nf; i = np.clip(np.searchsorted(ph, z), 1, len(ph)-1); a = (z-ph[i-1])/(ph[i]-ph[i-1]); V, U = ((lambda B: B[i-1]*(1-a.reshape(-1, *[1]*(B.ndim-1)))+B[i]*a.reshape(-1, *[1]*(B.ndim-1)))(np.concatenate([A[j][-1:], A[j], A[j][:1]])) for A in (V, U))
        sees = Q[:, :, 0].min(1) < L; S2 = 2; px = np.stack([Q[sees][:, :, 0]/L*w*S2, (1-Q[sees][:, :, 1]/H)*h*S2], -1); rgb = lambda v: (cmap(np.clip(v/lim/2+.5, 0, 1))[..., :3]*255).astype("u1"); first = len(tiles)
        for v in V:
            im = Image.new("RGB", (w*S2, h*S2)); dr = ImageDraw.Draw(im)
            for p, k in zip(px, rgb(v[sees])): dr.polygon([tuple(e) for e in p], fill=tuple(int(e) for e in k))
            tiles.append(im.resize((w, h), Image.LANCZOS))
        gx, gy = np.meshgrid((np.arange(w)+.5)/w*L, (h-.5-np.arange(h))/h*H); smooth = None
        if not shed or n == 48:                              # the smooth pictures of the guess: averages of the cells around every grid point, as viewers do
            _, i, back = np.unique(Q.reshape(-1, 2).round(6), axis=0, return_index=True, return_inverse=True); back = back.ravel(); XP = Q.reshape(-1, 2)[i]; tr = Delaunay(XP); near = NearestNDInterpolator(XP, np.arange(len(XP)))(gx, gy).astype(int); smooth = len(tiles)
            for v in V: pv = np.bincount(back, np.repeat(v, 4))/np.bincount(back); e = LinearNDInterpolator(tr, pv)(gx, gy); tiles.append(Image.fromarray(rgb(np.where(np.isnan(e), pv[near], e))))
        sx, sy = np.meshgrid((np.arange(nx)+.5)/nx*L, (np.arange(ny)+.5)/ny*H); near = NearestNDInterpolator(X, np.arange(len(X)))(sx, sy).astype(int); inside = np.hypot(sx-c, sy-c) < r; uv = np.array([np.where(inside[..., None], 0, u[near]) for u in U]); runs.append(dict(cells=len(Q), lift=round(float(lift), 3), n=nf, f=first, smooth=smooth, uv=base64.b64encode(np.clip(np.round(uv/2.2*127), -127, 127).astype("i1").tobytes()).decode())); print(d, len(Q), "lift", round(float(lift), 3), "frames", nf, "end", end)
    cols = 10; rows = -(-len(tiles)//cols); A = Image.new("RGB", (cols*w, rows*h)); [A.paste(t, ((i % cols)*w, (i//cols)*h)) for i, t in enumerate(tiles)]; A.save(D+"pillar.webp", quality=74, method=6); print("picture", A.size, os.path.getsize(D+"pillar.webp")//1000, "kB"); dump(dict(file="pillar.webp", cols=cols, w=w, h=h, long=L, high=H, pole=[c, c, r], nx=nx, ny=ny, right=1.0, runs=runs), "pillar.json")
def dam():
    import csv; sys.path.insert(0, R+"/media"); a = .05715; M = [r for r in csv.DictReader(l for l in open(R+"/benchmarks/dambreak_martin1952/data/front.csv") if l[0] != "#")]; out = {}; T = np.linspace(0, 6.2, 63)
    num = lambda s: np.array(re.search(r"internalField\s+nonuniform List<scalar>\s*\d+\s*\(([^)]*)\)", s)[1].split(), float)
    for k in (1, 2):
        d = f"{W}dambreak_martin1952/openfoam/dam{k}_24"; q = J(d+".json"); F = sorted((float(x), x) for x in os.listdir(d) if re.fullmatch(r"[\d.e+-]+", x) and os.path.exists(f"{d}/{x}/alpha.water")); tr = np.array([np.sqrt(k)*t*np.sqrt(9.81/a) for t, _ in F])+q["shift"]; al = np.array([num(open(f"{d}/{x}/alpha.water").read()).reshape(-1, 13*24) for _, x in F]); ny = al.shape[1]; h = (1.3 if k == 1 else 1.15)*k
        G = np.array([al[max(0, np.searchsorted(tr, t)-1)]*(1-w)+al[min(len(tr)-1, np.searchsorted(tr, t))]*w for t in T for w in [np.clip((t-tr[max(0, np.searchsorted(tr, t)-1)])/max(1e-9, tr[min(len(tr)-1, np.searchsorted(tr, t))]-tr[max(0, np.searchsorted(tr, t)-1)]), 0, 1)]])
        out[f"o{k}"] = dict(sheet(G, 6, f"dam{k}.webp", 90), file=f"dam{k}.webp", wide=13, high=h, t0=0, t1=6.2, T=rnd(q["T"]), Z=rnd(q["Z"]))
        out[f"m{k}"] = dict(Z=[float(r["Z"]) for r in M if r["n2"] == str(k)], T=[float(r["T_mean"]) for r in M if r["n2"] == str(k)], lo=[float(r["T_low"]) for r in M if r["n2"] == str(k)], hi=[float(r["T_high"]) for r in M if r["n2"] == str(k)])
    from scipy.interpolate import griddata; z = np.load(W+"dambreak_martin1952/fenicsx/fxdam1_20.npz"); q = J(W+"dambreak_martin1952/fenicsx/fxdam1_20.json"); x = z["x"]; print("fenicsx dam", x.min(0), x.max(0), z["t"][[0, -1]], z["f"].min(), z["f"].max(), q["T"][0], q["T"][-1], q["status"]); wide, high = x[:, 0].max(), x[:, 1].max(); gx, gy = np.meshgrid((np.arange(260)+.5)/260*wide, (np.arange(max(8, int(260*high/wide)))+.5)/max(8, int(260*high/wide))*high)
    sh = q["T"][0]-q["dt"]; G = np.array([np.nan_to_num(griddata(x, (f+1)/2, (gx, gy), "linear")) for f in z["f"]]); out["f1"] = dict(sheet(G, 6, "damf.webp", 90), file="damf.webp", wide=float(wide), high=float(high), t0=float(z["t"][0]+sh), t1=float(z["t"][-1]+sh), T=rnd(np.array(q["T"])[::4]), Z=rnd(np.array(q["Z"])[::4])); dump(out, "dam.json")


def vortices(n=24, nx=704, ny=131):                         # both tools at the same moments of one lift cycle
    from scipy.interpolate import griddata, NearestNDInterpolator
    q = np.load(W+"site/cyl/web.npz"); h = q["h"]; up = lambda t, l: (lambda i: t[i]-l[i]*(t[i+1]-t[i])/(l[i+1]-l[i]))(np.where((l[:-1] < 0) & (l[1:] >= 0))[0]); u = up(h[:, 0], h[:, 2]); u = u[u > 6.2]; P = np.diff(u).mean(); t = q["t"]; V = q["v"]; A = []
    for k in range(n): z = u[0]+P*k/n; i = np.clip(np.searchsorted(t, z), 1, len(t)-1); w = (z-t[i-1])/(t[i]-t[i-1]); A.append(V[i-1]*(1-w)+V[i]*w)
    small = lambda f: np.asarray(Image.fromarray(f.astype("f4")).resize((nx, ny), Image.BICUBIC)); A = np.array([small(f) for f in A])
    w = W+"cylinder_vortices/openfoam/"; N = 48; G = "grid48"; o = J(w+G+".json"); to, lo = np.array(o["t"]), np.array(o["cl"]); uo = up(to, lo); Po = np.diff(uo).mean(); H, r, c = .41, .05, .2; m, k_ = round(1.6*N), 3*N; g = (1-(1/20)**(1/(m-1)*(np.arange(m+1))))/(1-(1/20)**(m/(m-1))); s = np.linspace(0, 1, N+1); C = [(0, 0), (H, 0), (H, H), (0, H)]; B = []      # the grid of make.py, block by block
    for i in range(4): a, b = np.array(C[i]), np.array(C[(i+1) % 4]); E = a+(b-a)*s[:, None]; th = -3*np.pi/4+i*np.pi/2+s*np.pi/2; I = c+r*np.c_[np.cos(th), np.sin(th)]; B.append(E[None]+(I-E)[None]*g[:, None, None])
    v = 2**(1/(k_-1)*np.arange(k_+1)); x = H+(2.2-H)*(v-1)/(v[-1]-1); B.append(np.stack(np.meshgrid(x, H*s), -1)); X = np.vstack([((b[1:, 1:]+b[:-1, 1:]+b[1:, :-1]+b[:-1, :-1])/4).reshape(-1, 2) for b in B])
    T = sorted((float(a), a) for a in os.listdir(w+G) if re.fullmatch(r"[\d.]+", a) and float(a) > 5.4 and os.path.exists(f"{w}{G}/{a}/vorticity")); read = lambda z: np.array(re.findall(r"\(\S+ \S+ (\S+)\)", re.search(r"internalField.*?\n\(\n(.*?)\n\)\s*;", open(f"{w}{G}/{z}/vorticity").read(), re.S)[1]), float); F = np.array([read(a) for _, a in T]); ph = np.array([((z-uo[0])/Po) % 1 for z, _ in T]); j = np.argsort(ph); ph, F = np.r_[ph[j][-1]-1, ph[j], ph[j][0]+1], np.vstack([F[j][-1:], F[j], F[j][:1]])
    from scipy.spatial import Delaunay; from scipy.interpolate import LinearNDInterpolator
    gx, gy = np.meshgrid((np.arange(nx)+.5)/nx*2.2, (np.arange(ny)+.5)/ny*H); tri = Delaunay(X); near = NearestNDInterpolator(X, np.arange(len(X)))(gx, gy).astype(int); Bm = []
    for k in range(n): z = k/n; i = np.clip(np.searchsorted(ph, z), 1, len(ph)-1); q_ = (z-ph[i-1])/(ph[i]-ph[i-1]); f = F[i-1]*(1-q_)+F[i]*q_; e = LinearNDInterpolator(tri, f)(gx, gy); Bm.append(np.where(np.isnan(e), f[near], e))
    Bm = np.array(Bm); out = dict(period=float(P), wide=2.2, high=H, cyl=[.2, .2, .05]); lim = 25
    for name, a in (("fenicsx", A), ("openfoam", Bm)): out[name] = dict(sheet(a/lim/2+.5, 4, f"vort_{name}.webp", 88), file=f"vort_{name}.webp")
    print("periods", P, Po, "mean difference of the fields / 25:", np.abs(np.clip(A, -lim, lim)-np.clip(Bm, -lim, lim)).mean()/lim); dump(out, "vortices.json")


def bars():
    S_ = (("steel1090", 252, "Steel"), ("copperOFHC", 183, "Copper"), ("aluminium6061T6", 373, "Aluminium"), ("tantalum", 202, "Tantalum")); out, blob = [], []
    for m, u, n in S_:
        d = np.load(f"{W}impact_wilkins1973/fenicsx/fields_{m}_{u}.npz"); x, e, c = d["x"], d["e"], d["cells"]; x0 = x[0]; o = np.lexsort((x0[:, 0].round(7), x0[:, 1].round(7))); nr = len(np.unique(x0[:, 0].round(7))); nz = len(x0)//nr; cnt = np.bincount(c.ravel(), minlength=len(x0)); E = np.array([np.bincount(c.ravel(), np.repeat(f, 4), len(x0))/cnt for f in e]); X = x[:, o]*1e3; E = E[:, o]
        out.append(dict(name=n, speed=u, t=rnd(d["t"][::2]*1e6), nr=nr, nz=nz, measured=float(d["measured"]), length=23.47, computed=float(X[-1].reshape(nz, nr, 2)[-1, :, 1].max()/23.47), top=float(E.max()))); blob.append(dict(x=np.round(X[::2]/30*9999).astype(int).ravel().tolist(), e=np.round(E[::2]/3*9999).astype(int).ravel().tolist()))
    dump(blob, "barfields.json"); shots = {t: [dict(m=s["metal"], u=s["speed"], L=s["length_mm"], a=s["measured"], b=round(s["computed"], 4)) for s in J(f"{R}/benchmarks/impact_wilkins1973/{t}/results/summary.json")["shots"] if s.get("computed")] for t in ("fenicsx", "code_aster")}; dump(dict(bars=out, shots=shots), "bars.json"); print([(b["name"], b["nr"], b["nz"], b["measured"], b["computed"], b["top"]) for b in out], {k: len(v) for k, v in shots.items()})


def balloon():
    import csv; F = np.load(W+"rubber_balloon/fenicsx/fields_balloon.npz"); f, g = (J(f"{W}rubber_balloon/{t}/balloon.json")["runs"] for t in ("fenicsx", "getfem")); X = F["x"]; o = np.lexsort((X[:, 0].round(6), X[:, 1].round(6))); nx = len(np.unique(X[:, 0].round(6))); mid = o.reshape(-1, nx)[len(o)//nx//2]; out = {}
    for law in ("ogden", "neo"):
        Y = X[mid]+F[law][:, mid]; n = len(Y); q = f[law]; out[law] = dict(n=n, r=rnd(Y[:, ::2, 0]), z=rnd(Y[:, ::2, 1]), **{k: rnd(np.array(q[k])[1:n+1]*(735.56 if k == "pressure" else .1 if k == "radius" else 1)) for k in ("pressure", "radius", "stretch", "height")}); out[law]["getfem"] = {k: rnd(np.array(g[law][k])[1:]*(735.56 if k == "pressure" else .1 if k == "radius" else 1)) for k in ("pressure", "radius", "stretch")}
    D_ = [r for r in csv.DictReader(l for l in open(R+"/benchmarks/rubber_balloon/data/treloar1944.csv") if l[0] != "#")]; out["measured"] = {k: [float(r[k]) for r in D_] for k in ("pressure", "radius", "stretch")}; out["r0"] = rnd(X[mid][::2, 0]); dump(out, "balloon.json"); print({k: out[k]["n"] for k in ("ogden", "neo")}, len(out["r0"]))


def crack(m=224, n=48):
    from scipy.spatial import Delaunay; from scipy.interpolate import LinearNDInterpolator; g = (np.arange(m)+.5)/m*100; gx, gy = np.meshgrid(g, g); out = dict(size=m, speeds=[])
    for sp in ("12.8", "22.4", "32.5", "71.8"):
        o = dict(speed=float(sp))
        for tool, f in (("fenicsx", f"{W}crack_kalthoff2000/fenicsx/fields_plate_{sp}_256.npz"), ("getfem", f"{W}crack_kalthoff2000/getfem/fields_plate_{sp}_.35.npz")):
            d = np.load(f); x = d["x"]; x = x*(1e3 if x.max() < 1 else 1); t = d["t"]*1e6; I = np.linspace(0, len(t)-1, n).round().astype(int); tri = Delaunay(x); V, C = d["v"], d["d"]; w = lambda a: np.nan_to_num(LinearNDInterpolator(tri, a)(gx, gy)); fr = np.array([np.hstack([w(V[i])/float(sp), w(C[i])]) for i in I]); o[tool] = dict(sheet(fr, 8, f"crack_{tool}_{sp.replace('.', '')}.webp", 84), file=f"crack_{tool}_{sp.replace('.', '')}.webp"); o["t"] = rnd(t[I])
        out["speeds"].append(o)
    dump(out, "crack.json")


def raft(s=9):
    out = {}
    for k in ("aphros", "openfoam"):
        d = np.load(f"{W}bubble_raft/{k}/fields_raft.npz"); fr = []
        for i in range(len(d["t"])):
            a = Image.fromarray(d["a"][i][::-1]).resize((240, 256), Image.BICUBIC); im = Image.fromarray((np.clip((np.asarray(a).astype("f4")/255-.5)*3+.5, 0, 1)*.6*255).astype("u1")).resize((960, 1024), Image.BICUBIC); dr = ImageDraw.Draw(im)
            if f"s{i}" in d: [dr.line([(x*32, 1024-y*32) for x, y in p], fill=255, width=5) for p in d[f"s{i}"]*1e3 if abs(p[0, 0]-p[1, 0]) < 5]
            fr.append(np.asarray(im.resize((320, 341), Image.LANCZOS)).astype("f4")[::-1]/255)
        out[k] = dict(sheet(np.array(fr), 8, f"raft_{k}.webp", 82), file=f"raft_{k}.webp", t=rnd(d["t"]), count=[int(x) for x in d["n"]])
    dump(out, "raft.json"); print(out["openfoam"]["count"][::10])


if __name__ == "__main__":
    for p in sys.argv[1:] or "cases wall clips pillar finding dam vortices bars balloon crack raft".split(): globals()[p]()
