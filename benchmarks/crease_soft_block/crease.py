"""A soft block is compressed until its flat surface folds into a sharp crease (Hong, Zhao and Suo 2009). Shared by the tools: mesh, steps, evaluation. Plane strain, incompressible, shear modulus 1, half of the block (the crease is at x = 0).
A piece of the surface with the length FOLD is laid against the plane x = 0, which stands for the other half of the crease. The folded block is compared with the evenly compressed one. Below the critical compression the crease costs energy, above it sets energy free. Without a length of its own, the crease appears where the difference is zero."""
import json, os, time
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
CELL = float(os.environ.get("CELL", .05)); FOLD = float(os.environ.get("FOLD", .05)); W, H, STIFF = 1., 1., 1e4          # size of the cells at the tip / fold; length of the fold; stiffness of the contact
def mesh(name):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; p = [o.addPoint(*q, 0) for q in ((0, -H), (W, -H), (W, 0), (FOLD, 0), (0, 0))]; l = [o.addLine(p[i], p[(i+1) % 5]) for i in range(5)]; s = o.addPlaneSurface([o.addCurveLoop(l)]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s], 1, "BLOCK"); f = gmsh.model.mesh.field
    f.add("MathEval", 1); f.setString(1, "F", f"Min({CELL*FOLD:g}+.12*Min(Sqrt(x*x+y*y),Sqrt((x-{FOLD:g})^2+y*y)),.08)"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh.MeshSize"+k, 0) for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
rise = lambda e: H*(1/(1-e)-1)                               # the even block grows by this when it is compressed by e
even = lambda e: .5*((1-e)**2+1/(1-e)**2-2)*W*H              # energy of the even block
def drive(newton, energy, shot=None):
    """newton(compression, share of the fold that is closed): True if it converged, else nothing has changed; energy(): of the block"""
    t0 = time.time(); rows = []; e, d = 0., 0.
    def go(e1, d1, n):                                       # n steps; where one fails, longer ones first (the surface snaps there), then shorter ones
        nonlocal e, d
        s, e0, d0 = 0., e, d
        while s < 1-1e-9:
            for f in (1, 1.5, 2, 3, .5, .25, .1, .03):
                q = min(1, s+f/n)
                if newton(e0+(e1-e0)*q, d0+(d1-d0)*q): s = q; break
            else: raise SystemExit(f"no convergence at compression {e:.4f}, fold {d:.4f}")
            e, d = e0+(e1-e0)*s, d0+(d1-d0)*s; shot and shot(e, d)
    go(.30, 0., 3); go(.30, 1., 40)
    for c in np.arange(.30, .3701, .01): go(float(c), 1., 4); rows.append((float(c), (energy()-even(c))/FOLD**2)); print("compression %.3f energy of the crease %.6f  %.0f s" % (*rows[-1], time.time()-t0), flush=True)
    r = np.array(rows); out = dict(compression=r[:, 0].tolist(), energy=r[:, 1].tolist(), critical=float(brentq(CubicSpline(*r.T), r[0, 0], r[-1, 0])), wall=time.time()-t0); print("RESULT critical compression", out["critical"], flush=True); return out
