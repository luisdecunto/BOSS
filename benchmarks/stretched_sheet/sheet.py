"""A thin rubber sheet, clamped at two ends and pulled. Shared by the tools: material, measurement, path of the calculation, comparison.
Lengths / width of the sheet, stresses / (C10 + C01). A quarter of the sheet is enough: 0 < x < 1 along the pull (clamp at x = 1), 0 < y < 1/2 across; the wrinkles are the same on both sides of x = 0 and turned over on both sides of y = 0, as in the experiment."""
import csv, json, os, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
T, S = 1e-3, 6.21e4+1.58e5; C10, C01 = 6.21e4/S, 1.58e5/S          # thickness 0.14 mm / width 14 cm; Mooney-Rivlin constants of the latex (Panaitescu and others 2019)
STRAINS = np.r_[.12, np.arange(.14, .461, .02)], np.r_[.10, .08, .06, .05, .04, .035, .03, .025, .02, .015, .01]          # upwards and downwards from 0.12, where the wrinkles are large
def paper(who, kind): return np.array([[float(l[2]), float(l[3])] for l in csv.reader(q for q in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "panaitescu2019.csv")) if q[0] != "#") if l[0] == who and l[1] == kind])
seed = lambda x, y, a=2.5*T, l=.135: a*np.sin(2*np.pi*y/l)*np.exp(-(y/.17)**2)*np.cos(np.pi*x/2)**2
def newton(tool, q, strain, wmax=2e-3, steps=60):
    """tool.system(q, strain): residual and matrix at the free values. Small steps while the height changes a lot"""
    q = tool.pull(q, strain)
    for i in range(steps):
        r, K = tool.system(q); d = np.zeros(len(q)); d[tool.free] = sl.splu(K[tool.free][:, tool.free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.01, options=dict(SymmetricMode=True)).solve(r[tool.free]); s = np.abs(d[tool.heights]).max(); q = q-d*min(1., wmax/max(s, 1e-30), .1/max(np.abs(d).max(), 1e-30))
        if np.abs(d).max() < 1e-9: return q, i+1
    return None, steps
def shape(y, w):
    """height / thickness and wavelength of the wrinkles on the middle line, y on the stretched sheet, from 0 to the edge (turned over on the other side): twice the distance between the two highest places next to the middle"""
    from scipy.interpolate import CubicSpline
    f = CubicSpline(y, w); g = np.linspace(0, .9*y[-1], 9001); v = f(g); a = np.abs(v).max()
    if a < .02*T: return a/T, None
    k = np.where((np.abs(v[1:-1]) > np.abs(v[:-2])) & (np.abs(v[1:-1]) >= np.abs(v[2:])))[0]+1; return a/T, float(4*g[k[0]]), (float(2*(g[k[1]]-g[k[0]])) if len(k) > 1 else None)
def run(tool, unknowns):
    t0 = time.time(); R, F = {}, {}
    for path in STRAINS:
        q = tool.start(seed) if path is STRAINS[0] else F[.12]
        for e in path:
            e = round(float(e), 4); p, n = newton(tool, q, e)
            if p is None:          # half way first
                m, _ = newton(tool, q, (e+last)/2); p, n = newton(tool, m, e); assert p is not None, e
            q = p; last = e; F[e] = q; y, w = tool.line(q); s = shape(y, w); R[e] = dict(height=s[0], length=s[1]); print(f"strain {e:.3f} height {s[0]:.3f} lengths {s[1:]} steps {n} {time.time()-t0:.0f} s", flush=True)
            if s[0] < 1e-3 and e != .12: break
    judge(R, unknowns, time.time()-t0); return F
def judge(R, unknowns, wall):
    from scipy.interpolate import PchipInterpolator as P
    e = np.array(sorted(R)); h = np.array([R[k]["height"] for k in e]); f = P(e, h); g = np.linspace(e[0], e[-1], 4001); v = f(g); i = v.argmax(); out = lambda lev: (float(g[i:][v[i:] < lev][0]) if (v[i:] < lev).any() else None); l = np.array([[k, R[k]["length"]] for k in e if R[k]["length"] and R[k]["height"] > .3]); d = dict(top=float(v[i]), at=float(g[i]), gone=out(.5), curve=[[float(a), float(b)] for a, b in zip(e, h)], lengths=l.tolist(), unknowns=unknowns, wall=wall)
    for who in ("measured", "calculated"): H, L = paper(who, "height"), paper(who, "length"); a = H[(H[:, 0] > .02) & (H[:, 0] < .44)]; j = H[:, 1].argmax(); x = np.linspace(H[j, 0], H[-1, 0], 4001); z = np.interp(x, H[:, 0], H[:, 1]); d[who] = dict(top=float(H[j, 1]), at=float(H[j, 0]), gone=float(x[z < .5][0]), height=float(np.abs(np.interp(a[:, 0], e, h, right=0)-a[:, 1]).max()/H[j, 1]), length=float(max(abs(np.interp(x_, l[:, 0], l[:, 1])/y_-1) for x_, y_ in L if l[0, 0] <= x_ <= l[-1, 0])), at02=float(np.interp(.2, L[:, 0], L[:, 1])))
    d["length02"] = float(np.interp(.2, l[:, 0], l[:, 1])); json.dump(d, open("sheet.json", "w")); print("RESULT", {k: q for k, q in d.items() if k not in ("curve", "lengths")}, flush=True)
