"""Shared mesh for the contact benchmark: soft half cylinder (radius 1, flat side up) above a soft slab, plane strain.
Usage: python mesh.py <contact cell size> <output prefix>. Groups: 1 cylinder, 2 slab, 11 top, 12 arc, 21 slab bottom, 22 slab surface."""
import sys, gmsh
h, out = float(sys.argv[1]), sys.argv[2]; gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.geo; P, L = g.addPoint, g.addLine
c, a, p, b = P(0, 1, 0), P(-1, 1, 0), P(0, 0, 0), P(1, 1, 0); t1, t2, a1, a2 = L(b, c), L(c, a), g.addCircleArc(a, c, p), g.addCircleArc(p, c, b)
cyl = g.addPlaneSurface([g.addCurveLoop([t1, t2, a1, a2])]); q = [P(x, y, 0) for x, y in ((-3, -2), (4, -2), (4, 0), (-3, 0))]; l = [L(q[i], q[(i+1) % 4]) for i in range(4)]; slab = g.addPlaneSurface([g.addCurveLoop(l)]); g.synchronize()
A = gmsh.model.addPhysicalGroup
for d, tags, n, name in ((2, [cyl], 1, "CYL"), (2, [slab], 2, "SLAB"), (1, [t1, t2], 11, "TOP"), (1, [a1, a2], 12, "ARC"), (1, [l[0]], 21, "BOT"), (1, [l[2]], 22, "SURF")): A(d, tags, n); gmsh.model.setPhysicalName(d, n, name)
f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"Min({h}+0.2*Abs(y)+0.25*Max(x-1.6,0)+0.25*Max(-x-0.9,0),0.4)"); f.setAsBackgroundMesh(1)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"): gmsh.option.setNumber("Mesh."+k, 0)
gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(out+".msh")
print("nodes", len(gmsh.model.mesh.getNodes()[0])); gmsh.finalize()
