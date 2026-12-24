"""A crack in an acrylic beam with three holes (Ingraffea and Grigoriu 1990). Shared by the tools: mesh, growth of the crack, comparison with the measured path. Lengths in inches, load 1 lbf.
Origin at the lower left corner. The crack grows in short straight steps in the direction in which the tension across its tip is largest. After each step the beam gets a new mesh.
A tool only has to give the displacement of the nodes; the two stress intensities follow from a fit of the exact series (Williams) to the displacements around the tip."""
import json, os, time
import numpy as np
E, NU, L, H, RH = 4.75e5, .35, 20., 8., .25; HOLES = np.array([(6., 2.75), (6., 4.75), (6., 6.75)]); G, KA = E/2/(1+NU), 3-4*NU          # stiffness in psi, size of the beam, radius and centres of the holes; plane strain
TESTS = dict(middle=(4., 1.), around=(5., 1.5), lower=(5.25, 1.5))          # place and height of the first notch
DA, CELL = float(os.environ.get("DA", .1)), float(os.environ.get("CELL", .12))          # longest step; size of the cells at the tip / step
def mesh(P, tip, name):
    """triangles with middle nodes; the crack is a slit that is .006 wide and closes at its tip. tip: size of the cells there"""
    import gmsh
    P = np.array(P); d = np.diff(P, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; m = np.vstack([n[0], (n[1:]+n[:-1])/2, n[-1]]); w = np.r_[np.full(len(P)-1, .003), 0.][:, None]; A, B = P+m*w, (P-m*w)[::-1]
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; q = [(0, 0)]+[tuple(p) for p in A]+[tuple(p) for p in B[1:]]+[(19, 0), (L, 0), (L, H), (10, H), (0, H)]; q.insert(1, (1, 0)); pt = [o.addPoint(*p, 0) for p in q]; loop = o.addCurveLoop([o.addLine(pt[i], pt[(i+1) % len(pt)]) for i in range(len(pt))]); hs = []
    for c in HOLES: z = o.addPoint(*c, 0); a = [o.addPoint(c[0]+RH*np.cos(t), c[1]+RH*np.sin(t), 0) for t in np.arange(4)*np.pi/2]; hs.append(o.addCurveLoop([o.addCircleArc(a[i], z, a[(i+1) % 4]) for i in range(4)]))
    s = o.addPlaneSurface([loop]+hs); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s], 1, "BEAM"); f = gmsh.model.mesh.field; t = P[-1]; holes = "Min(Min(%s),%s)" % (",".join("Abs(Sqrt((x-%g)^2+(y-%g)^2)-%g)" % (*c, RH) for c in HOLES[:2]), "Abs(Sqrt((x-%g)^2+(y-%g)^2)-%g)" % (*HOLES[2], RH))
    f.add("MathEval", 1); f.setString(1, "F", f"Min(Min({tip:g}+.18*Sqrt((x-{t[0]:g})^2+(y-{t[1]:g})^2),.03+.2*{holes}),.5)"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh.MeshSize"+k, 0) for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature")]
    gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
def series(r, t, terms=6):                                   # columns of the exact series: opening and sliding part of each term
    C = []
    for n in range(terms+1):
        s = (-1)**n; q = np.tile(r**(n/2)/2/G, 2); C += [q*np.r_[(KA+n/2+s)*np.cos(n*t/2)-n/2*np.cos((n-4)*t/2), (KA-n/2-s)*np.sin(n*t/2)+n/2*np.sin((n-4)*t/2)], q*np.r_[-(KA+n/2-s)*np.sin(n*t/2)+n/2*np.sin((n-4)*t/2), (KA-n/2+s)*np.cos(n*t/2)+n/2*np.cos((n-4)*t/2)]]
    return C
def intensity(P, X, U, size):
    """K1, K2 from the displacements U of the nodes X between .25 and .9 of size around the tip"""
    P = np.array(P); d = P[-1]-P[-2]; a = np.arctan2(d[1], d[0]); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); x = (X-P[-1])@R.T; r = np.hypot(*x.T); i = (r > .25*size) & (r < .9*size); r, t, u = r[i], np.arctan2(x[i, 1], x[i, 0]), U[i]@R.T; A = np.array(series(r, t)).T; w = np.maximum(np.abs(A).max(0), 1e-300); k = np.linalg.lstsq(A/w, np.r_[u[:, 0], u[:, 1]], rcond=None)[0]/w
    return k[2]*np.sqrt(2*np.pi), -k[3]*np.sqrt(2*np.pi), a
def gap(p): return float((np.hypot(*(HOLES-p).T)-RH).min())
def grow(test, solve):
    """solve(name of the mesh, gmsh): coordinates and displacements of the nodes"""
    x, h = TESTS[test]; P = [np.array([x, 0.]), np.array([x, h])]; t0 = time.time(); K, end = [], None
    for step in range(200):
        g = gap(P[-1]); da = min(DA, max(.02, .3*g)); size = min(.9*DA, .8*g, np.hypot(*(P[-1]-P[-2]))*(3 if step == 0 else 1.5)); z = mesh(P, CELL*size, test); X, U = solve(test, z); k1, k2, a = intensity(P, X, U, size); K.append((k1, k2)); th = 0. if abs(k2) < 1e-9*k1 else 2*np.arctan((k1-np.sqrt(k1*k1+8*k2*k2))/(4*k2)); q = P[-1]+da*np.array([np.cos(a+th), np.sin(a+th)]); P.append(q)
        if step % 5 == 0: print("%s step %d tip %.3f %.3f K1 %.3f K2/K1 %.4f nodes %d %.0f s" % (test, step, *P[-2], k1, k2/k1, len(X), time.time()-t0), flush=True)
        if gap(q) < .03: end = int(np.argmin(np.hypot(*(HOLES-q).T))); break
        if q[1] > H-.2: break
    return np.array(P), K, end
def measured(): return {k: np.array(v) for k, v in json.load(open(os.path.join(os.environ.get("BLOSS_DATA", "data"), "measured.json"))).items()}
SHIFT = dict(middle=4., around=3.25, lower=2.5)              # height at which the sideways path is compared
def at_height(P, y):                                         # x where the path first reaches this height
    P = np.array(P); k = int(np.argmax(P[:, 1] >= y)); a, b = P[k-1], P[k]; return float(a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])) if P[:, 1].max() >= y else None
def dense(P): s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, s[-1], 1500); return np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]
def judge(results, wall):
    M = measured(); out = {}
    for k, (P, K, end) in results.items():
        x0, h = TESTS[k]; m = M[k]; m = m[m[:, 1] > h]; D = dense(P[1:]); d = np.array([np.hypot(*(D-p).T).min() for p in m]); s = np.hypot(*np.diff(m, axis=0).T).sum(); out[k] = dict(path=P.tolist(), K=[list(map(float, q)) for q in K], end_hole=None if end is None else ("lower", "middle", "upper")[end], shift=at_height(P, SHIFT[k])-x0, shift_measured=at_height(M[k], SHIFT[k])-x0, mean_distance=float(d.mean()), largest_distance=float(d.max()), measured_length=float(s), steps=len(K)); print("RESULT", k, {a: b for a, b in out[k].items() if not isinstance(b, list)}, flush=True)
    json.dump(dict(out, wall=wall), open("paths.json", "w"))
