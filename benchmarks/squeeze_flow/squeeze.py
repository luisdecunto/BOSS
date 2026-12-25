"""Fluid squeezed between two round plates by a constant force, as food between tongue and palate. Shared by the tools: fluids, experiments, exact answers, comparison.
A tool gives, for a layer of radius R and thickness H, the speed W at which the plates approach. The radius over time follows from the volume, which stays the same."""
import csv, json, os, time
import numpy as np
GLYCEROL = dict(k=.867, n=1., cut=1.); PVP = dict(k=32., n=.771, cut=.712)          # Rinkens and others 2023, tables 2 and 4: viscosity k below the shear rate cut, above it k (rate/cut)^(n-1)
CASES = {"I": (GLYCEROL, 2.89, .204e-6, 7.55e-3), "II": (GLYCEROL, 5.79, .204e-6, 7.12e-3), "III": (GLYCEROL, 8.56, .204e-6, 7.33e-3), "V": (PVP, 2.89, .553e-6, 11.8e-3), "VI": (PVP, 8.56, .575e-6, 12.2e-3), "VII": (PVP, 2.89, .129e-6, 5.62e-3), "VIII": (PVP, 8.56, .159e-6, 6.38e-3)}          # fluid, force (N), volume (m3), first radius (m): tables 5, 6 and 7
RMAX = .042; THIN = .02          # largest radius; thickness / radius for the comparison with the theory of thin layers
def measured(c): return np.array([[float(l[1]), float(l[2])] for l in csv.reader(q for q in open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "rinkens2023.csv")) if q[0] != "#") if l[0] == c])
def thin_power(k, n, R, H, W): return np.pi*k*((2*n+1)*W/(4*n))**n*R**(n+3)/((n+3)*(H/2)**(2*n+1))          # exact force for a very thin layer of a power-law fluid; n = 1: Stefan 1874
def thin_newton(c, t): f, F, V, R0 = CASES[c]; return R0*(1+8*F*V**2*t/(3*f["k"]*np.pi**3*R0**8))**.125          # Rinkens and others, equation 15b
def find(force, F, W):
    """speed W at which the force is F; the force grows as a power of the speed"""
    a = np.log(W); fa = np.log(force(W)/F); b = a-fa
    for _ in range(12):
        fb = np.log(force(np.exp(b))/F)
        if abs(fb) < 1e-7: break
        a, fa, b = b, fb, b-fb*(b-a)/(fb-fa)
    return float(np.exp(b))
def run(force, mesh, unknowns):
    """force(fluid, R, H, W): force of the tool"""
    t0 = time.time(); d = dict(thin={}, cases={}, unknowns=unknowns)
    for name, n in (("newton", 1.), ("thinning", .5)): R, k = 1e-2, 1.; H, W = THIN*R, 1e-5; d["thin"][name] = dict(force=force(dict(k=k, n=n, cut=1e-3, pure=True), R, H, W), exact=thin_power(k*1e-3**(1-n), n, R, H, W)); print(name, d["thin"][name], flush=True)
    for c, (f, F, V, R0) in CASES.items():
        x = np.linspace(np.log(R0), np.log(RMAX), 26); R = np.exp(x); W = []
        for r in R: H = V/(np.pi*r*r); W.append(find(lambda w: force(f, r, H, w), F, W[-1]*(H/Hold)**3*(Rold/r)**4 if W else 2*F*H**3/(3*np.pi*f["k"]*r**4))); Hold, Rold = H, r
        from scipy.interpolate import CubicSpline
        g = np.linspace(x[0], x[-1], 4001); rate = np.exp(CubicSpline(x, np.log(np.array(W)*np.pi*R*R/(2*V)))(g)); t = np.r_[0, np.cumsum((1/rate[1:]+1/rate[:-1])/2*np.diff(g))]; M = measured(c); r = np.exp(np.interp(M[:, 0], t, g)); e = r/M[:, 1]-1; q = dict(R=R.tolist(), W=W, t=t[::40].tolist(), r=np.exp(g[::40]).tolist(), tm=M[:, 0].tolist(), rm=M[:, 1].tolist(), worst=float(abs(e).max()), mean=float(np.sqrt((e**2).mean())), last=float(r[-1]), last_measured=float(M[-1, 1]), wall=time.time()-t0)
        if f["n"] == 1: q["r1"], q["r1_thin"] = float(np.exp(np.interp(1., t, g))), float(thin_newton(c, 1.))
        d["cases"][c] = q; print(c, f"largest difference {q['worst']:.1%}, mean {q['mean']:.1%}", [f"{v:+.1%}" for v in e[::5]], q.get("r1"), q.get("r1_thin"), flush=True)
    d["wall"] = time.time()-t0; json.dump(d, open("squeeze.json", "w"))
