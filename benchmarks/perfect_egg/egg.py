"""A soft-boiled egg (Lorig 2026). Shared by the tools: sizes, cooking methods, mesh, evaluation. The egg is a ball of 22 mm radius with a yolk of 11 mm. Heat enters from the water through a thin layer (1000 W/m2K). Units: mm, s, C, with heat in 1e-3 J (so conductivities are in W/mK)."""
import json, os, time
import numpy as np
RY, R, RW = 11., 22., 19.25; LAM = dict(yolk=.34, white=.52); RHOC = {k: LAM[k]/a for k, a in (("yolk", .13), ("white", .17))}; FILM = 1.; START = 20.          # radii of yolk and egg, place in the white where the paper reads (1.925 cm; it writes 1.93); conductivity, diffusivity in mm2/s; film in 1e-3 W/mm2K
MIN = 60.; METHODS = dict(boil=[(32*MIN, 100.)], bath65=[(32*MIN, 65.)], periodic=[(2*MIN, 100.), (2*MIN, 30.)]*8, three=[(17.26*MIN, 65.), (66., 100.), (30*MIN-17.26*MIN-66, 1.)])          # (duration, temperature of the water)
CELL = float(os.environ.get("CELL", 1.2)); DT = float(os.environ.get("DT", 1.2))
PAPER = dict(boil=(99.7, 100., 99.7, 100.), bath65=(64.9, 65., 64.9, 65.), periodic=(65.4, 43.2, 66., 86.8), three=(None, None, 65., 85.))          # table 2: yolk and white at the end, highest yolk, highest white
def mesh(name, shape="ball", order=2):
    """half section, x the distance from the axis, y up. shape: ball, or egg (an egg of the same volume, only for the picture)"""
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo
    def outline(rad, move=0.):
        t = np.linspace(-np.pi/2, np.pi/2, 41); x, y = rad*np.cos(t), rad*np.sin(t)
        if shape == "egg": x, y = x*(1-.17*np.sin(t)), y*1.3; v = np.trapezoid(np.pi*x**2, y); f = (4/3*np.pi*rad**3/v)**(1/3); x, y = f*x, f*y; y -= (y.max()+y.min())/2*0
        return np.c_[x, y+move]
    def curve(P):
        if shape == "ball": a = np.hypot(*P[0]); c = o.addPoint(0, 0, 0); q = [o.addPoint(0, -a, 0), o.addPoint(a, 0, 0), o.addPoint(0, a, 0)]; return q[0], q[2], [o.addCircleArc(q[0], c, q[1]), o.addCircleArc(q[1], c, q[2])]
        q = [o.addPoint(max(x, 0) if 0 < i < len(P)-1 else 0, y, 0) for i, (x, y) in enumerate(P)]; return q[0], q[-1], [o.addSpline(q)]
    shape_y = "ball" if shape == "ball" else shape; Y = curve(outline(RY)) if shape == "ball" else None
    if Y is None: a = RY; c = o.addPoint(0, -1., 0); q = [o.addPoint(0, -1.-a, 0), o.addPoint(a, -1., 0), o.addPoint(0, a-1., 0)]; Y = (q[0], q[2], [o.addCircleArc(q[0], c, q[1]), o.addCircleArc(q[1], c, q[2])])
    W = curve(outline(R)); axis = o.addLine(Y[1], Y[0]); low, high = o.addLine(W[0], Y[0]), o.addLine(Y[1], W[1]); s1 = o.addPlaneSurface([o.addCurveLoop(Y[2]+[axis])]); s2 = o.addPlaneSurface([o.addCurveLoop(W[2]+[-high]+[-c for c in Y[2][::-1]]+[-low])]); o.synchronize(); [gmsh.model.addPhysicalGroup(2, [s], i, n) for i, (s, n) in enumerate(((s1, "YOLK"), (s2, "WHITE")), 1)]; gmsh.model.addPhysicalGroup(1, W[2], 3, "SHELL"); [gmsh.option.setNumber("Mesh.MeshSize"+k, CELL) for k in ("Min", "Max")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(order); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
def reference(phases, dt=.6, n=440):
    """the same in one dimension along the radius, with fine cells and short steps"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    r = np.linspace(0, R, n+1); h = R/n; m = (r[1:]+r[:-1])/2; lam = np.where(m < RY, LAM["yolk"], LAM["white"]); rc = np.where(m < RY, RHOC["yolk"], RHOC["white"]); cut = np.r_[0, m, R]; part = lambda a, b: (b**3-a**3)/3; C = np.array([rc[max(i-1, 0)]*part(cut[i], r[i])+rc[min(i, n-1)]*part(r[i], cut[i+1]) for i in range(n+1)]); g = lam*m**2/h; K = sp.diags([np.r_[g, 0]+np.r_[0, g], -g, -g], [0, 1, -1]).tolil(); K[n, n] += FILM*R**2; K = K.tocsc(); lu = sl.splu((sp.diags(C)*1.5/dt+K).tocsc()); l1 = sl.splu((sp.diags(C)/dt+K).tocsc()); T = np.full(n+1, START); out = [(0., START, START)]; t = 0.; f = np.zeros(n+1)
    for D, w in phases:
        f[n] = FILM*R**2*w; old = None
        for _ in range(round(D/dt)): new = l1.solve(C*T/dt+f) if old is None else lu.solve(C*(2*T-.5*old)/dt+f); old, T = T, new; t += dt; out.append((t, T[0], np.interp(RW, r, T)))
    return np.array(out)
def judge(run, unknowns, wall):
    """run: {method: array of (time, yolk in the middle, white at RW)}"""
    out = {}
    for k, H in run.items():
        H = np.asarray(H); E = reference(METHODS[k]); d = np.abs(np.array([np.interp(H[:, 0], E[:, 0], E[:, i]) for i in (1, 2)]).T-H[:, 1:])[H[:, 0] > 20].max(); i, j = H[:, 1].argmax(), H[:, 2].argmax(); q = dict(end=H[-1, 1:].tolist(), top=[float(H[i, 1]), float(H[j, 2])], when=[float(H[i, 0]/60), float(H[j, 0]/60)], worst=float(d), t=(H[:, 0]/60).round(4).tolist(), yolk=H[:, 1].round(3).tolist(), white=H[:, 2].round(3).tolist()); out[k] = q; print("RESULT", k, {a: np.round(b, 3).tolist() for a, b in q.items() if a in ("end", "top", "when", "worst")}, "paper", PAPER[k], flush=True)
    json.dump(dict(out, unknowns=unknowns, wall=wall), open(os.environ.get("HERE", ".")+"/egg.json", "w"))
