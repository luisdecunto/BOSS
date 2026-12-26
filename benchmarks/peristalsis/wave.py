"""Waves of the wall push fluid through a round tube, as in the gut. Seen from the moving wave the flow is steady. Shared by the tools: mesh, theory for long waves, comparison.
Lengths / mean radius R, speeds / speed of the wave c. Wall: h = 1 + chi cos(2 pi x / L), highest at x = 0; it moves only up and down, so seen from the wave with (-1, -h'). No pressure difference from wave to wave. Re = c R / viscosity."""
import csv, json, os, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
CASES = [(0, L, c) for L in (1, 2, 4, 6) for c in (.2, .4, .6, .8)]+[(100, L, c) for L in (2, 4, 6) for c in (.2, .4, .6, .8)]; LONG = 40.
wall = lambda x, L, c: 1+c*np.cos(2*np.pi*x/L); slope = lambda x, L, c: -2*np.pi*c/L*np.sin(2*np.pi*x/L)
def long_wave(c):
    """waves much longer than the tube is wide (Shapiro, Jaffrin and Weinberg 1969): flow per time in the lab, and speed on the axis under the crest seen from the wave"""
    x = (np.arange(4000)+.5)/4000; h = 1+c*np.cos(2*np.pi*x); q = -np.pi*np.mean(h**-2)/np.mean(h**-4); H = 1+c; return q+np.pi*(1+c*c/2), 2*q/np.pi/H**2+1
def trap_long():
    from scipy.optimize import brentq
    return brentq(lambda c: long_wave(c)[1], .1, .6)          # from here on fluid travels along with the wave: a bolus
def grid(L, c, nx, nr): x = np.linspace(-.5, .5, nx+1)*L; e = np.linspace(0, 1, nr+1); return x, e
def newton(system, U, keep, T, steps=14):
    """system(U): residual and matrix; T: joins the two ends of the wave; keep: free values after joining"""
    for i in range(steps):
        r, K = system(U); r, K = (T.T@r)[keep], (T.T@K@T).tocsr()[keep][:, keep]; d = np.zeros(T.shape[1]); d[keep] = sl.splu(K.tocsc()).solve(r); U = U-T@d
        if np.abs(d).max() < 1e-9*(1+np.abs(U).max()): return U
        if not np.abs(d).max() < 1e4: break
    return None
def climb(solve, target):
    """from slow flow up to the Reynolds number in steps; a step that fails is halved"""
    U, at, step = solve(0., None), 0., 25.
    while at < target:
        V = solve(min(at+step, target), U)
        if V is None: step /= 2; assert step > .5, (at, step)
        else: U, at, step = V, min(at+step, target), step*1.5
    return U
def closed(x, r, psi):
    """points on closed streamlines: around every minimum of the stream function inside, up to the level at which the lines open to the axis or to the next wave. x, r: places before bending"""
    from scipy.ndimage import label, minimum_filter
    x, r = np.round(x, 9), np.round(r, 9); o = np.lexsort((r, x)); P = (psi*np.sign(psi[r.argmax()]))[o].reshape(len(np.unique(x)), -1); out = np.zeros(P.shape, bool); low = (P == minimum_filter(P, 5)); low[:, :2] = low[:, -2:] = False; low[:2] = low[-2:] = False; top = P.max()
    def part(s, k): return (lambda L: L == L[k])(label(P < s)[0])
    for k in zip(*np.where(low)):
        if out[k]: continue
        a, b = P[k], top
        for _ in range(40):
            s = (a+b)/2; q = part(s, k)
            if q[0].any() or q[-1].any() or q[:, 0].any(): b = s
            else: a = s
        q = part(a, k); out |= q if q[k] else False
    m = np.zeros(len(psi), bool); m[o] = out.ravel(); return m
def bolus(x, r, psi, w):
    """share of the fluid that travels with the wave; w: volumes"""
    return float(w[closed(x, r, psi)].sum()/w.sum())
def judge(R, unknowns, wall_, **more):
    D = [l for l in csv.reader(q for q in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "josipovic2026.csv")) if q[0] not in "#k")]; far = {}
    for k, a, b, c, v in D: a, b, c, v = int(a), int(b), float(c), float(v); r = R[a, b, c]; r[k+"_paper"] = v; e = abs(r["flow" if k == "flow" else "volume"]/v-1); far.setdefault(f"{k}{a}" if k == "flow" or not a else f"{k}{a}_{c}", []).append(e)
    far = {k: float(max(v)) for k, v in far.items()}; d = dict(far=far, cases={f"{a}_{b}_{c}": r for (a, b, c), r in R.items()}, unknowns=unknowns, wall=wall_, **more); json.dump(d, open("wave.json", "w")); [print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in r.items()}, flush=True) for k, r in d["cases"].items()]; print("RESULT", {k: v for k, v in d.items() if k != "cases"}, flush=True)
