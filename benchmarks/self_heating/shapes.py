"""Meshes: a strip, a quarter of a circle (roll and ball) and an eighth of a cube. T = 0 on the outer surface. Needs gmsh."""
import os
H = float(os.environ.get("CELL", .06))
def quarter(name):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.geo; c, a, b = o.addPoint(0, 0, 0), o.addPoint(1, 0, 0), o.addPoint(0, 1, 0); s = o.addPlaneSurface([o.addCurveLoop([o.addLine(c, a), o.addCircleArc(a, c, b), o.addLine(b, c)])]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [s], 1, "BODY"); [gmsh.option.setNumber("Mesh.MeshSize"+k, H) for k in ("Min", "Max")]; gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.write(name+".msh"); return gmsh
outside = dict(slab=lambda x: abs(x[0]-1) < 1e-9, roll=lambda x: x[0]**2+x[1]**2 > 1-1e-9, ball=lambda x: x[0]**2+x[1]**2 > 1-1e-9, cube=lambda x: (x[0] > 1-1e-9) | (x[1] > 1-1e-9) | (x[2] > 1-1e-9))
