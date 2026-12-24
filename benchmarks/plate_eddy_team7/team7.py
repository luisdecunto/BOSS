"""TEAM problem 7: an aluminium plate with a hole lies under a coil with alternating current. Shared by the tools: grid, coil, solver for the equations, comparison with the measurements.
Unknown: vector potential A (edge elements of second order). curl(1/mu curl A) + i w sigma A = J. The coil enters as J = curl T with T upright, equal to current/height inside the coil and falling to zero across the winding, so its current is closed exactly."""
import csv, json, os, sys, time
import numpy as np
MU, SIGMA, AIR, CURRENT = 4e-7*np.pi, 3.526e7, 100., 2742.          # AIR: a trace of conductivity that makes A unique outside the plate (3e-6 of the plate)
FINE = int(os.environ.get("FINE", 0)); FREQ = (50, 200)
def lines(far, near, end):                                   # grid lines in m; FINE = -1 or 1: about 1.4 times larger or smaller cells near the plate, with the edges of the metal kept
    q = [far[0]]
    for a, b, n in near: q += list(np.linspace(a, b, max(1, round(n*1.4**FINE))+1)[1:] if q[-1] == a else np.linspace(a, b, max(1, round(n*1.4**FINE))+1))
    return np.array([*far[1:], *q, *end])*1e-3
edge = lambda a, b, n: [(a, a+12, 2), (a+12, b-12, n), (b-12, b, 2)]          # two thin cells along every edge of the metal
X = lines((0, -1353, -600, -250, -110, -45, -15), [(0, 18, 3)]+edge(18, 126, 4)+edge(126, 294, 7), (309, 340, 400, 540, 900, 1647)); Y = lines((0, -1353, -600, -250, -110, -45, -15), [(0, 18, 3)]+edge(18, 126, 4)+edge(126, 294, 7), (309, 340, 400, 540, 900, 1647)); Z = lines((0, -300, -120, -40, -12), [(0, 19, 4), (19, 49, 3), (49, 149, 3)], (190, 270, 449))
plate = lambda x, y, z: (z > 0) & (z < .019) & (x > 0) & (x < .294) & (y > 0) & (y < .294) & ~((x > .018) & (x < .126) & (y > .018) & (y < .126))
def coil(x, y, z):                                           # T: the winding is 25 mm thick around a square of 150 mm with corners of 25 mm
    d = np.hypot(x-np.clip(x, .144, .244), y-np.clip(y, .05, .15)); return CURRENT/.1*np.clip((.05-d)/.025, 0, 1)*((z > .049) & (z < .149))
def read_measured():
    """The side that faces the coil must carry the larger current. In the table the smaller one is there, so we take its two current lists the other way round. Its times for the currents do not fit ours either: judge() compares its value at 0 degrees with ours a quarter period later and the sign changed, and its value at 90 degrees with ours at 0 and the sign changed. For the field, table and calculation use the same times."""
    other = dict(Jtop="Jbottom", Jbottom="Jtop"); R = [r for r in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/measured.csv") if l[0] != "#")]; return {k: {n: np.array([float(r[n]) for r in R if r["what"] == other.get(k[0], k[0]) and r["y"] == k[1]]) for n in ("x", "re50", "im50", "re200", "im200")} for k in (("B", "72"), ("B", "144"), ("Jtop", "72"), ("Jbottom", "72"))}
NAMES = {("B", "72"): "B72", ("B", "144"): "B144", ("Jtop", "72"): "Jtop", ("Jbottom", "72"): "Jbottom"}
def points(k, x):                                            # for the currents on an edge of the plate or the hole: .2 mm inside the metal
    x = np.asarray(x, float)*1e-3; y = np.full(len(x), float(k[1])*1e-3)
    if k[0][0] == "J": x = np.where(x == 0, 2e-4, np.where(x == .018, .0178, np.where(x == .126, .1262, x)))
    return np.c_[x, y, np.full(len(x), dict(B=.034, Jtop=.019-1e-6, Jbottom=1e-6)[k[0]])]
def solve(K, W, b):
    """(K + i W) x = b, K and W real (scipy, only free unknowns): iteration on the real and the imaginary part, preconditioned with one factorisation of K + W (Axelsson's PRESB)"""
    from petsc4py import PETSc; import scipy.sparse.linalg as sl
    H = (K+W).tocsr(); d = np.sqrt(H.diagonal()); r = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr)); H.data[abs(H.data) < 1e-12*d[r]*d[H.indices]] = 0; H.eliminate_zeros(); A = PETSc.Mat().createAIJ(H.shape, csr=(H.indptr.astype("i4"), H.indices.astype("i4"), H.data)); A.setOption(PETSc.Mat.Option.SPD, True); q = PETSc.KSP().create(); q.setOperators(A); q.setType("preonly"); q.getPC().setType("cholesky"); q.getPC().setFactorSolverType("mumps"); u, v = A.createVecs(); n = len(b)
    def inv(f): u.array[:] = f; q.solve(u, v); return v.array.copy()
    def pre(r): h = inv(r[:n]+r[n:]); y = inv(r[n:]-W@h); return np.r_[h-y, y]
    c = []; op = sl.LinearOperator((2*n, 2*n), lambda x: np.r_[K@x[:n]-W@x[n:], W@x[:n]+K@x[n:]]); f = np.r_[b, 0*b]; x, info = sl.gmres(op, f, M=sl.LinearOperator((2*n, 2*n), pre), rtol=1e-8, restart=60, maxiter=2, callback=c.append, callback_type="pr_norm"); r = np.linalg.norm(op@x-f)/np.linalg.norm(f); print("unknowns", 2*n, "iterations", len(c), "residual", r, flush=True); assert info == 0; [z.destroy() for z in (q, A, u, v)]; return x[:n]+1j*x[n:]
def judge(field, wall):
    """field(what, points, frequency): Bz in T or Jy in A/m2, complex, time factor exp(iwt)"""
    M, out = read_measured(), {}; fine = np.linspace(0, 288, 145)
    for f in FREQ:
        for k, m in M.items():
            s = 1e4 if k[0] == "B" else 1e-6; g = lambda x: (lambda v: (s*v.real, -s*v.imag) if k[0] == "B" else (s*v.imag, -s*v.real))(field(k[0][0], points(k, x), f)); a, b = g(m["x"]); ra, rb = m[f"re{f}"], m[f"im{f}"]; top = np.hypot(ra, rb).max(); q = f"{NAMES[k]}_{f}"; keep = (m["x"] > 126) | (m["x"] < 0) if k[0][0] == "J" else m["x"] > -1
            out[q] = dict(x=m["x"].tolist(), re=a.tolist(), im=b.tolist(), error=float(np.sqrt(np.mean(((a-ra)**2+(b-rb)**2)[keep]))/top), peak=float(np.hypot(a, b).max()), peak_measured=float(top)); xf = fine if k[0] == "B" else np.r_[np.linspace(0, 18, 10), np.linspace(126, 288, 82)]; fa, fb = g(xf); out[q]["line"] = dict(x=xf.tolist(), re=fa.round(5).tolist(), im=fb.round(5).tolist()); print("RESULT", q, "error %.4f peak %.3f measured %.3f" % (out[q]["error"], out[q]["peak"], top), flush=True)
    json.dump(dict(out, wall=wall), open("team7.json", "w"))
if __name__ == "__main__" and sys.argv[1:] == ["solve"]:     # for matrices that another tool has written
    import scipy.sparse as sp
    t0 = time.time(); whole = lambda f: (lambda u: (u+sp.triu(u, 1).T).tocsr())(sp.load_npz(f)); K, M, q = whole("K.npz"), whole("M.npz"), np.load("b.npz"); A = {}
    for f in FREQ: a = np.zeros(int(q["size"]), complex); a[q["free"]] = solve(K, 2*np.pi*f*M, q["b"]); A[f"A{f}"] = a
    np.savez("solution.npz", wall=time.time()-t0, **A); [os.remove(f) for f in ("K.npz", "M.npz")]
