"""Cylinder with air around it, curved triangles. python mesh.py CELLS_PER_WAVELENGTH      half: the lower half is the mirror image"""
import sys
import gmsh
from micro import *
n = float(sys.argv[1]) if len(sys.argv) > 1 else 10
for k, a in RADII.items():
    R = outer(a); gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.occ; d = g.addDisk(0, 0, 0, R, R); c = g.addDisk(0, 0, 0, a, a); g.fragment([(2, d)], [(2, c)]); g.synchronize()
    S = {s: gmsh.model.occ.getMass(2, s) for _, s in gmsh.model.getEntities(2)}; food = min(S, key=S.get); air = max(S, key=S.get); L = {l: gmsh.model.occ.getMass(1, l) for _, l in gmsh.model.getEntities(1)}; rim = max(L, key=L.get); skin = min(L, key=L.get)
    for dim, e, t in ((2, food, 1), (2, air, 2), (1, skin, 3), (1, rim, 4)): gmsh.model.addPhysicalGroup(dim, [e], t)
    h1, h0 = min(2*np.pi/abs(K1)/n, a/5), 2*np.pi/K0/n/1.5; f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"{h1}+{h0-h1}*Min(1,Max(0,(sqrt(x*x+y*y)-{a*1.02})/.05))"); f.setAsBackgroundMesh(1); [gmsh.option.setNumber(o, 0) for o in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature")]
    gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.write(f"{k}.msh"); gmsh.finalize()
