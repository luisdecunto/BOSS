"""Disc-shaped crack of radius 1 in a wet porous solid (Biot). Shear modulus 1, Poisson's ratio 0.2, liquid and grains incompressible, permeability / viscosity 1.
Two loads: "pull" (the faces are pushed apart with stress 1, liquid can leave freely at the faces) and "leak" (liquid pressure 1 in the crack enters the pores, no push)."""
import json
import numpy as np
from scipy.special import erfc
G, NU, KAP = 1., .2, 1.; LA = 2*G*NU/(1-2*NU); CV = KAP*(LA+2*G); L = 150.; SUB = 24          # blocks of equal time steps, the next block has steps twice as long
BLOCKS = 1e-8*2.**np.arange(37); TIMES = np.cumsum(SUB*BLOCKS)
opening = lambda nu: 4*(1-nu)/np.pi/G                       # in the centre, stress 1 (Sneddon 1946); undrained: nu = 1/2
FLOW = 8*KAP                                                # steady flow out of a disc of radius 1 at pressure 1 into an endless medium, both faces (same as the electric capacity of a disc)
def pores(z, t): return erfc(z/2/np.sqrt(CV*t))             # above the centre for very short times only: later the swelling layer sucks at the solid around it
def leak(t, q):                                             # flow / flow into a half-space at rest, 2 pi KAP/sqrt(pi CV t), extrapolated to time zero (parabola in sqrt(t))
    y = q*np.sqrt(np.pi*CV*t)/(2*np.pi*KAP); k = (t > 3e-5) & (t < 3e-3); return float(np.polyfit(np.sqrt(t[k]), y[k], 2)[2])
def mesh(f=1., name="porous.msh"):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.geo; p = [g.addPoint(*q, 0) for q in ((0, 0), (1, 0), (L, 0), (L, L), (0, L))]; l = [g.addLine(p[i], p[(i+1) % 5]) for i in range(5)]; g.addPlaneSurface([g.addCurveLoop(l)], 1); g.synchronize(); F = gmsh.model.mesh.field; F.add("MathEval", 1)
    F.setString(1, "F", f"{f}*Min(.001+.12*Sqrt((x-1)^2+y^2), Min(.005+.25*Sqrt((Max(x-1,0))^2+y^2), 15))"); F.setAsBackgroundMesh(1); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]
    gmsh.model.addPhysicalGroup(2, [1], 10); [gmsh.model.addPhysicalGroup(1, [q], i+1) for i, q in enumerate(l)]; gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.write(name); return gmsh          # lines: 1 crack, 2 plane ahead of it, 3 far side, 4 far top, 5 axis
def judge(r, wall, unknowns):
    """r: per load the opening in the centre w(t), the flow through both faces q(t), and pores above the centre at one time"""
    w, q = r["pull"]["w"], r["leak"]["q"]; z, p, tp = r["leak"]["z"], r["leak"]["p"], r["leak"]["tp"]
    d = dict(early=w[0], early_exact=opening(.5), late=w[-1], late_exact=opening(NU), flow_late=q[-1], flow_exact=FLOW, leak_early=leak(TIMES, np.array(q)), suction=float(min(p)), unknowns=unknowns, wall=wall, t=TIMES.tolist(), w=list(map(float, w)), q=list(map(float, q)), w_leak=list(map(float, r["leak"]["w"])), z=list(map(float, z)), p=list(map(float, p)), tp=float(tp)); json.dump(d, open("porous.json", "w")); print("RESULT", {k: v for k, v in d.items() if not isinstance(v, list)})
