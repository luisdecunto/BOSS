"""Why spaghetti breaks into more than two pieces (Audoly and Neukirch 2005). Shared by the tools: exact solution, steps in time, evaluation.
A rod is bent evenly, held at s = 1 and by a moment at s = 0. At t = 0 it breaks at s = 0: the moment is gone. Length, bending stiffness, mass per length and the first curvature are 1. Small deflections: w_tt + w_ssss = 0.
Exact as long as the held end does not matter: curvature = 2 S(s / sqrt(2 pi t)) with the Fresnel integral S. The wave spreads and slows down, but its peak stays at 1.428."""
import json, os, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.special import fresnel
N = int(os.environ.get("N", 800)); LOOK = (5e-5, 1e-4, 2e-4, 4e-4); STEPS = ((2e-7, 4e-4, 25), (1e-5, .06, 20)); PEAK = 2*fresnel(2**.5)[0]; PLACE = 2*np.pi**.5          # cells; times of the comparison; (step, until, every how many steps a picture is kept); peak and its place / sqrt(t)
exact = lambda s, t: 2*fresnel(s/np.sqrt(2*np.pi*t))[0]
def march(K, M, w, curvature):
    """K, M: stiffness and mass of the free unknowns, w: first shape. Second order in time (generalised alpha), waves shorter than a step are damped. Returns times and curvatures"""
    r = .8; am, af = (2*r-1)/(r+1), r/(r+1); g = .5-am+af; b = .25*(1-am+af)**2; v = 0*w; a = sl.splu(M.tocsc()).solve(-(K@w)); T, C = [0.], [curvature(w)]; t = 0.
    for h, end, keep in STEPS:
        lu = sl.splu(((1-am)*M+(1-af)*b*h*h*K).tocsc()); n = round((end-t)/h); t0 = t; t = end
        for i in range(1, n+1): p = w+h*v+h*h*(.5-b)*a; q = lu.solve(-(K@((1-af)*p+af*w))-am*(M@a)); w = p+b*h*h*q; v = v+h*((1-g)*a+g*q); a = q; (i % keep == 0) and (T.append(t0+i*h), C.append(curvature(w)))
    return np.array(T), np.array(C)
def judge(s, T, C, unknowns, wall, more={}):
    """s: places, C: curvature there at the times T"""
    rows = []; f = np.linspace(0, 1, 4001)
    for t in LOOK:
        i = int(np.abs(T-t).argmin()); c = np.interp(f, s, C[i]); top = f[c.argmax()]; u = np.abs(f/top-1) < .15; q2 = np.polyfit(f[u]/top-1, c[u], 4); g = np.linspace(-.12, .12, 2401); v = np.polyval(q2, g); j = v.argmax(); z = np.linspace(.3, 10, 400)*np.sqrt(T[i]); k = np.interp(z, s, C[i])-exact(z, T[i]); rows.append(dict(t=float(T[i]), peak=float(v[j]), place=float(top*(1+g[j])/np.sqrt(T[i])), error=float(np.sqrt(np.mean(k**2))), curvature=np.interp(f[::20], s, C[i]).round(5).tolist()))
    m = C[:, s > .02]; i, j = np.unravel_index(m.argmax(), m.shape); out = dict(rows=rows, peak=float(np.mean([q["peak"] for q in rows])), peak_exact=float(PEAK), place=float(np.mean([q["place"] for q in rows])), place_exact=float(PLACE), error=float(max(q["error"] for q in rows)), highest=float(m[i, j]), highest_t=float(T[i]), highest_s=float(s[s > .02][j]), s=f[::20].tolist(), unknowns=unknowns, wall=wall); H = os.environ.get("HERE", "."); json.dump(out, open(H+"/rod.json", "w")); np.savez_compressed(H+"/fields.npz", s=s, T=T, C=C.astype("f4"), **more); print("RESULT", {k: v for k, v in out.items() if k not in ("rows", "s")}, [(q["t"], round(q["peak"], 4), round(q["place"], 3), round(q["error"], 4)) for q in rows], flush=True)
