"""Runs five benchmarks once more in FEniCSx and keeps their fields for the website (work/site/): vortices behind a cylinder, convection, 2D bubble, magnet, squeezed block. About 15 minutes.
python site/fields_again.py     The scripts of the benchmarks are used as they are, with a few lines added that write the fields."""
import os, shutil, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B, O = R+"/benchmarks/", R+"/work/site/"
def job(d, src, args, change, *more):
    os.makedirs(O+d, exist_ok=True); s = open(B+src).read()
    for a, b in change(s) if callable(change) else change: assert a in s, (src, a[:60]); s = s.replace(a, b, 1)
    open(f"{O}{d}/run.py", "w").write(s); [shutil.copy(B+m, O+d) for m in more]; print(d, flush=True); subprocess.run([sys.executable, "run.py", *args.split()], cwd=O+d, env=dict(os.environ, BLOSS_LIB=R+"/lib", OMP_NUM_THREADS="1", MPLBACKEND="Agg"), check=True)
between = lambda s, a, b: s[s.index(a):s.index(b)]
job("cyl", "cylinder_vortices/fenicsx/cylinder.py", ".006 .004 7 web", lambda s: [("every = max", '''from dolfinx import geometry
NX, NY = 770, 143; gx, gy = np.meshgrid((np.arange(NX)+.5)/NX*2.2, (np.arange(NY)+.5)/NY*.41); PT = np.c_[gx.ravel(), gy.ravel(), 0*gx.ravel()]; cc = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(geometry.bb_tree(m, 2), PT), PT); hit = np.array([len(cc.links(i)) > 0 for i in range(len(PT))]); cel = np.array([cc.links(i)[0] for i in np.where(hit)[0]]); shots = []
every = max'''), ("    if vid and n % every", "    if n*dt > 6.2 and n % 2 == 0:\n        vort.interpolate(ve); z = np.zeros(len(PT), 'f4'); z[hit] = vort.eval(PT[hit], cel)[:, 0]; shots.append((n*dt, z.reshape(NY, NX)))\n    if vid and n % every"), ("print(res)", "np.savez_compressed('web.npz', t=[a for a, _ in shots], v=np.array([b for _, b in shots], 'f4'), h=h); print(res)")])
job("re/cav", "convection_cavity/fenicsx/cavity.py", "", lambda s: [(s[s.index("    tri = triangulation(T0); show"):], '''    from dolfinx import geometry
    g_ = (np.arange(200)+.5)/200; GX, GY = np.meshgrid(g_, g_); P = np.c_[GX.ravel(), GY.ravel(), 0*GX.ravel()]; cc = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(geometry.bb_tree(m, 2), P), P); ce = np.array([cc.links(i)[0] for i in range(len(P))]); o = {}
    for R_, (a, b) in fields.items(): f = fem.Function(T0); f.x.array[:] = a; h = fem.Function(V0); h.x.array[:] = b.ravel(); o[f"T{R_:g}"] = f.eval(P, ce).reshape(200, 200).astype("f4"); o[f"u{R_:g}"] = h.eval(P, ce).reshape(200, 200, 2).astype("f4")
    np.savez_compressed("web.npz", **o)
''')])
job("re/hys", "bubble_hysing2009/fenicsx/bubble.py", "32 0.01 0.006 web", lambda s: [(between(s, 'if tag == "fine":\n    vid', "N = int(round(3/dt))"), '''from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
gx, gy = np.meshgrid((np.arange(100)+.5)/200, (np.arange(400)+.5)/200); DT = Delaunay(X[:, :2]); smp = lambda q: LinearNDInterpolator(DT, q)(gx, gy).astype("f4"); web = []
'''), (between(s, '    if tag == "fine" and n % 4', "h = np.array(hist); np.save("), '''    if n % 10 == 0 or n == 1: web.append((n*dt, smp(c.x.array[mS]), smp(np.linalg.norm(w.x.array[mV].reshape(-1, 2), axis=1)[perm])))
np.savez_compressed("web.npz", t=[a for a, _, _ in web], f=np.array([a for _, a, _ in web]), s=np.array([a for _, _, a in web]))
''')])
job("re/mag", "magnet_wire/fenicsx/magnet_fx.py", "", lambda s: [("from magnet import *", "from magnet import *\nCASES = [(d, mu) for d in (1.1, 1.25, 1.5, 2., 2.5, 3., 4., 5.) for mu in (3., 1000.)]"), ("if d == 2.:", "if True:"), ('keep[f"a{mu:g}"]', 'keep[f"a{mu:g}_{d:g}"]'), ('keep[f"b{mu:g}"]', 'keep[f"b{mu:g}_{d:g}"]'), (s[s.index("n = len(a.x.array)"):], 'np.savez_compressed("web.npz", d=[r["d"] for r in rows], mu=[r["mu"] for r in rows], wire=[r["wire"] for r in rows], **keep)\n')], "magnet_wire/magnet.py")
job("re/man", "porous_mandel/fenicsx/mandel_fx.py", "16 4", [("mid.append(float(w0.x.array[dp[0]]))", "allp.append(w0.x.array[dp].copy()); mid.append(float(w0.x.array[dp[0]]))"), ("mid, pl, tt, prof, last = [], [], [], {}, None", "mid, pl, tt, prof, last = [], [], [], {}, None; allp = []"), ("r = dict(unknowns", 'np.savez_compressed("web.npz", x=Xp[line, 0], t=tt, p=np.array(allp), plate=pl); r = dict(unknowns')], "porous_mandel/mandel.py")
