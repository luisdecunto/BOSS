"""A soft block is compressed until its flat surface folds into a sharp crease (Hong, Zhao and Suo 2009). Shared by the tools: mesh, steps, evaluation. Plane strain, incompressible, shear modulus 1, half of the block (the crease is at x = 0).
A point of the surface is pushed in by DEPTH. The surface beside it folds against the plane x = 0, which stands for the other half of the crease. Below the critical compression the block pushes the point out, above it pulls it in. Where the force is zero, the crease can stand by itself."""
import json, os, time
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
CELL = float(os.environ.get("CELL", .02)); DEPTH = float(os.environ.get("DEPTH", .05)); W, H, STIFF = 1., 1., 1e3          # size of the cells at the tip / depth; stiffness of the contact
def mesh(name):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; p = [o.addPoint(*q, 0) for q in ((0, -H), (W, -H), (W, 0), (0, 0))]; l = [o.addLine(p[i], p[(i+1) % 4]) for i in range(4)]; s = o.addPlaneSurface([o.addCurveLoop(l)]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s], 1, "BLOCK"); f = gmsh.model.mesh.field
    f.add("MathEval", 1); f.setString(1, "F", f"Min({CELL*DEPTH:g}+.12*Sqrt(x*x+y*y),.08)"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh.MeshSize"+k, 0) for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
rise = lambda e: H*(1/(1-e)-1)                               # the even block grows by this when it is compressed by e
def drive(newton, force, shot=None):
    """newton(compression, depth, damping): True if it converged, else nothing has changed; force(): on the point, upward positive"""
    def solve(e, d):
        """The surface snaps into the fold. Then we follow it with damping against the last state, which is taken away step by step until the plain equations hold."""
        if newton(e, d, 0.): return True
        c, ok = .1, 0
        for i in range(120):
            if newton(e, d, c): ok += 1; c /= 1.5
            else: c *= 4
            if c > 1e3: return False
            if ok > 5 and c < .05 and newton(e, d, 0.): print("    snapped after", i+1, "damped steps at compression %.3f depth %.4f" % (e, d), flush=True); return True
        return False
    t0 = time.time(); rows = []; e, d = 0., 0.
    def go(e1, d1, n):                                       # n steps, halved when needed
        nonlocal e, d
        s, h, e0, d0 = 0., 1/n, e, d
        while s < 1-1e-9:
            h = min(h, 1-s)
            if solve(e0+(e1-e0)*(s+h), d0+(d1-d0)*(s+h)): s += h; e, d = e0+(e1-e0)*s, d0+(d1-d0)*s; h = min(1.5*h, 1/n)
            else: h /= 2; assert h > 1/n/64, f"no convergence at compression {e:.4f}, depth {d:.4f}"
    go(.30, 0., 3); go(.30, DEPTH, 50)
    for c in np.arange(.30, .4001, .01): go(float(c), DEPTH, 2); rows.append((float(c), force())); print("compression %.3f force %.6f  %.0f s" % (*rows[-1], time.time()-t0), flush=True)
    r = np.array(rows); out = dict(compression=r[:, 0].tolist(), force=r[:, 1].tolist(), critical=float(brentq(CubicSpline(*r.T), r[0, 0], r[-1, 0])), wall=time.time()-t0); print("RESULT critical compression", out["critical"], flush=True); return out, go
