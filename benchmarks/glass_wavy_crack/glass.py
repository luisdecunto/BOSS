"""A hot glass strip is lowered slowly into cold water, and a crack follows the cold (Yuse and Sano 1993). Shared by the tools: mesh, temperature, growth of the crack, evaluation.
Units: half width of the strip, temperature difference, stiffness and expansion are 1. P = half width x speed / heat diffusion. KC = toughness / (stiffness x expansion x temperature difference x root of the half width).
Temperature: 0 in the water, 1-exp(-P d) at the distance d from its surface (Corson and others 2009, equation 4). The crack grows when K1 at its tip reaches KC, in the direction without sliding (K2 = 0)."""
import json, os, sys, time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, fsolve
NU = .22; G, KA = 1/2/(1+NU), (3-NU)/(1+NU); STEP, CELL = float(os.environ.get("STEP", .02)), float(os.environ.get("CELL", .12)); ZONE = .9; FRONT = np.r_[.02, .08, np.arange(.15, .96, .08), 1.1, 1.3]          # plane stress; length of a step, size of the cells at the tip / step, distances between tip and water that are tried
def temperature(x, front, P): d = np.clip(x-front, 0, None); return 1-np.exp(-P*d)
def mesh(C, tip, name, growth=.15):
    """the strip from the end that is already cold to 3 half widths ahead of the tip; the crack is a slit .004 wide that closes at its tip"""
    import gmsh
    C = np.array(C); C = np.vstack([[0, C[0, 1]], C]) if C[0, 0] > 0 else C; d = np.diff(C, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; m = np.vstack([n[0], (n[1:]+n[:-1])/2, n[-1]]); w = np.minimum(.002, .02*np.hypot(*(C-C[-1]).T))[:, None]; U, D = C+m*w, (C-m*w)[::-1]; L = C[-1, 0]+3
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; q = [(0, -1), (L, -1), (L, 1), (0, 1)]+[tuple(p) for p in U]+[tuple(p) for p in D[1:]]; pt = [o.addPoint(*p, 0) for p in q]; s = o.addPlaneSurface([o.addCurveLoop([o.addLine(pt[i], pt[(i+1) % len(pt)]) for i in range(len(pt))])]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s], 1, "GLASS"); f = gmsh.model.mesh.field; t = C[-1]
    f.add("MathEval", 1); f.setString(1, "F", f"Min({tip:g}+{growth:g}*Sqrt((x-{t[0]:g})^2+(y-({t[1]:g}))^2),.14+.3*Max({t[0]:g}-1.5-x,0))"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh.MeshSize"+k, 0) for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh, L
def series(r, t, terms=6):                                   # exact series around a crack tip (Williams), then the free expansion for an even temperature and for one that rises along or across the crack
    C = []
    for n in range(terms+1):
        s = (-1)**n; q = np.tile(r**(n/2)/2/G, 2); C += [q*np.r_[(KA+n/2+s)*np.cos(n*t/2)-n/2*np.cos((n-4)*t/2), (KA-n/2-s)*np.sin(n*t/2)+n/2*np.sin((n-4)*t/2)], q*np.r_[-(KA+n/2-s)*np.sin(n*t/2)+n/2*np.sin((n-4)*t/2), (KA-n/2+s)*np.cos(n*t/2)+n/2*np.cos((n-4)*t/2)]]
    z = r*np.exp(1j*t); return C+[np.r_[f.real, f.imag] for f in (z, z*z/2, -1j*z*z/2)]
def intensity(C, X, U, size):
    """K1, K2 for several displacement fields U (fields, nodes, 2) from the nodes between .25 and 1 of size around the tip"""
    C = np.array(C); d = C[-1]-C[-2]; a = np.arctan2(d[1], d[0]); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); x = (X-C[-1])@R.T; r = np.hypot(*x.T); i = (r > .25*size) & (r < size); A = np.array(series(r[i], np.arctan2(x[i, 1], x[i, 0]))).T; w = np.maximum(np.abs(A).max(0), 1e-300); u = np.einsum("fnj,ij->fni", U[:, i], R); k = np.linalg.lstsq(A/w, np.hstack([u[..., 0], u[..., 1]]).T, rcond=None)[0].T/w
    return k[:, 2]*np.sqrt(2*np.pi), -k[:, 3]*np.sqrt(2*np.pi), a
def grow(name, solve, P, KC, y0, length, start=2., after=None):
    """solve(name, gmsh, L, fronts, P): nodes, displacements for each place of the water surface"""
    C = [np.array([start-STEP, y0]), np.array([start, y0])]; t0 = time.time(); D, T = [], []
    while C[-1][0] < start+length:
        g, L = mesh(C, CELL*STEP, name); X, U = solve(name, g, L, C[-1][0]-FRONT, P); k1, k2, a = intensity(C, X, U, ZONE*STEP); z = k2/np.maximum(k1, .2*KC); th = -2*np.arctan(2*z/(1+np.sqrt(1+8*z*z))); k = np.cos(th/2)**2*(k1*np.cos(th/2)-3*k2*np.sin(th/2)); above = np.where(k > KC)[0]          # th: direction without sliding; k: opening intensity in that direction
        if not len(above): print(name, "the crack stops, largest intensity", k.max()); break
        j = above[-1]; assert j < len(FRONT)-1; l = brentq(CubicSpline(FRONT, k-KC), FRONT[j], FRONT[j+1]); at = lambda f: float(CubicSpline(FRONT, f)(l)); D.append((l, at(k2))); k2 = at(k2); s = (l-FRONT[j])/(FRONT[j+1]-FRONT[j]); after and len(D) % 2 and after(C[-1], C[-1][0]-l, (1-s)*U[j]+s*U[j+1]); T.append(a+at(th)); b = T[-1] if len(T) < 3 else 1.5*T[-1]-.5*T[-2]; C.append(C[-1]+STEP*np.array([np.cos(b), np.sin(b)]))      # the next straight step gets the mean direction (second order)
        if len(D) % 20 == 0: print("%s step %d tip %.3f %.4f water %.3f behind, K2/K1 %.4f, nodes %d, %.0f s" % (name, len(D), *C[-1], D[-1][0], k2/KC, len(X), time.time()-t0), flush=True)
    return np.array(C[1:])
def dispersion(solve, P=5., A=.01, h=float(os.environ.get("WAVE", .02)), start=4.):
    """crack paths A cos(qx) and A sin(qx): where both have no K2 at the tip, a small wave neither grows nor fades. That gives the wavelength and the toughness at which snaking begins."""
    F, W, guess = (np.arange(.2, .62, .03), np.array([9., 9.9, 10.8]), [9.9, .37]) if P == 5 else (np.arange(.12, .5, .025), np.array([10.5, 11.5, 12.5]), [11.5, .28]); Z = []; s = [0., .001]
    while s[-1] < start: s.append(s[-1]+min(h, .3*s[-1]))
    x = start-np.array([v for v in s if v < start]+[start])[::-1]          # points of the path, closer and closer towards the tip
    for q in W:
        r = []
        for f, slope in ((np.cos, 0.), (np.sin, q)): C = np.c_[x, A*f(q*(x-start))]; g, L = mesh(C, .0001, "wave", .1); X, U = solve("wave", g, L, start-F, P); k1, k2, a = intensity(C, X, U, ZONE*.001); r.append((k2+k1/2*(A*slope-a))/A)          # last term: the last piece of the path lies along the chord, not along the tangent
        Z.append((k1, *r)); print("wave number", q, "done", flush=True)
    v = lambda n, q, l: np.polyval(np.polyfit(W, [float(CubicSpline(F, z[n])(l)) for z in Z], 2), q); s, _, ok, _ = fsolve(lambda p: [v(1, *p), v(2, *p)], guess, full_output=True); assert ok == 1; return dict(threshold=float(CubicSpline(F, Z[1][0])(s[1])), wavelength=float(2*np.pi/s[0]), water=float(s[1]))
def main(solve, after=None):
    t0 = time.time(); m = sys.argv[1]
    if m == "start":
        C = [[2-STEP, 0], [2, 0]]; g, L = mesh(C, CELL*STEP, "straight"); f = np.r_[-.1, -.05, np.arange(0, .1, .01), FRONT[3:]]; X, U = solve("straight", g, L, 2-f, 5.); k = intensity(C, X, U, ZONE*STEP)[0]; r = dict(distance=f.tolist(), K1=k.tolist(), largest=float(k.max()), **dispersion(solve), faster=dispersion(solve, 7.89)); print("RESULT straight crack: largest K1 %.4f   snaking begins below %.4f, wavelength %.4f   faster: %.4f, %.4f" % (k.max(), r["threshold"], r["wavelength"], r["faster"]["threshold"], r["faster"]["wavelength"]))
    else:
        C = grow("path"+m, solve, 7.89, 1/float(m), .15, 5.5 if m == "8.44" else 4., after=after); i = C[:, 0] > C[-1, 0]-1.2; z = C[i]; n = [k for k in range(1, len(z)) if z[k-1, 1]*z[k, 1] < 0]; c = [z[k-1, 0]-z[k-1, 1]*(z[k, 0]-z[k-1, 0])/(z[k, 1]-z[k-1, 1]) for k in n]; r = dict(path=C.tolist(), length=float(C[-1, 0]-2), amplitude=float(np.ptp(z[:, 1])/2), wavelength=float(2*np.mean(np.diff(c))) if len(c) > 1 else None); print("RESULT 1/K =", m, {k: v for k, v in r.items() if k != "path"})
    json.dump(dict(r, wall=time.time()-t0), open(m+".json", "w"))
