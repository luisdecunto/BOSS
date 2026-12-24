"""A quarter of the cross-section through the axis, curved triangles. python mesh.py CELL_SIZE_AT_THE_DROP"""
import sys
import gmsh
from drop import BOX
h = float(sys.argv[1]) if len(sys.argv) > 1 else .06; gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); g = gmsh.model.geo; P = [g.addPoint(*q, 0, s) for q, s in (((0, 0), 1.5*h), ((1, 0), h), ((0, 1), h), ((BOX, 0), 1.2), ((0, BOX), 1.2), ((2.5, 0), 3*h), ((0, 2.5), 3*h))]
o, a, b, A, B, a2, b2 = P; L = g.addLine; r1, r2, r3 = L(o, a), L(a, a2), L(a2, A); z1, z2, z3 = L(b, o), L(b2, b), L(B, b2); s, mid, far = g.addCircleArc(a, o, b), g.addCircleArc(a2, o, b2), g.addCircleArc(A, o, B)
S = [g.addPlaneSurface([g.addCurveLoop(l)]) for l in ([r1, s, z1], [r2, mid, z2, -s], [r3, far, z3, -mid])]; g.synchronize()
for d, e, t in ((2, S[:1], 1), (2, S[1:], 2), (1, [s], 3), (1, [far], 4), (1, [r1, r2, r3], 5), (1, [z1, z2, z3], 6)): gmsh.model.addPhysicalGroup(d, e, t)
gmsh.option.setNumber("Mesh.ElementOrder", 2); gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.model.mesh.generate(2); gmsh.write("drop.msh"); gmsh.finalize()
