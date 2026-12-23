"""Two meshes that do not match at the interface: the liquid around the beam (for FEniCSx) and the beam (for GetFEM). python mesh.py CELL_LIQUID CELL_BEAM"""
import sys
import gmsh, numpy as np
def make(name, size, beam):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; b = o.addRectangle(.22, .19, 0, .38, .02); disk = lambda: [(2, o.addDisk(.2, .2, 0, .05, .05))]
    if beam: o.cut([(2, b)], disk())
    else: o.cut([(2, o.addRectangle(0, 0, 0, 2.5, .41))], disk()+[(2, b)])
    o.synchronize(); F = gmsh.model.mesh.field; near = [t for _, t in gmsh.model.getEntities(1) if all(q > 1e-3 for q in gmsh.model.getBoundingBox(1, t)[:2]) and gmsh.model.getBoundingBox(1, t)[3] < .61 and gmsh.model.getBoundingBox(1, t)[4] < .4]
    F.add("Distance", 1); F.setNumbers(1, "CurvesList", near); F.setNumber(1, "Sampling", 300); F.add("MathEval", 2); F.setString(2, "F", f"Min({size}+0.1*F1, 0.03)"); F.setAsBackgroundMesh(2); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]
    gmsh.model.mesh.generate(2); t, x, _ = gmsh.model.mesh.getNodes(); x = x.reshape(-1, 3)[:, :2]; at = np.zeros(int(t.max())+1, int); at[t.astype(int)] = np.arange(len(t)); c = at[gmsh.model.mesh.getElementsByType(2)[1].astype(int)].reshape(-1, 3); gmsh.finalize()
    used = np.unique(c); new = np.zeros(len(x), int); new[used] = np.arange(len(used)); x, c = x[used], new[c]; e = x[c]; turn = (e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 1, 1]-e[:, 0, 1])*(e[:, 2, 0]-e[:, 0, 0]) < 0; c[turn] = c[turn][:, ::-1]; np.savez(name, x=x, c=c); print(name, len(x), "points", len(c), "cells")
make("liquid.npz", float(sys.argv[1]), False); make("beam.npz", float(sys.argv[2]), True)
