"""FEniCSx: does shrinking explain the difference? The same drying, water only (it does not depend on the temperature here), in coordinates that move with the dry matter. The slice loses exactly the volume of the water, the same in all directions. python shrinkage.py"""
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from banana import *
SOL, n = 1590., 16; m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [2*n, n], mesh.CellType.quadrilateral); X = m.geometry.x; X[:, 0] = RAD*(1-(1-X[:, 0])**2); X[:, 1] = HALF*(1-(1-X[:, 1])**2)          # density of the dry matter (sugar and starch), kg/m3
V = fem.functionspace(m, ("Lagrange", 2)); M, Mo, s = fem.Function(V), fem.Function(V), ufl.TestFunction(V); r = ufl.SpatialCoordinate(m)[0]; dt = fem.Constant(m, 1.); f = np.sort(mesh.locate_entities_boundary(m, 1, lambda x: np.isclose(x[0], RAD) | np.isclose(x[1], HALF))); ds = ufl.ds(subdomain_data=mesh.meshtags(m, 1, f, np.full(len(f), 1, "i4")))(1); dx = ufl.dx(metadata={"quadrature_degree": 6}); hm = transfer(.7)[1]; vol = fem.assemble_scalar(fem.form(fem.Constant(m, 1.)*r*dx)); fM = fem.form(M*r*dx)
R = [q for q in csv.DictReader(l for l in open(os.environ["BLOSS_DATA"]+"/banana.csv") if l[0] != "#")]; t, w = (np.array([float(q[k]) for q in R]) for k in ("minutes", "water")); out = {}
for name, on in (("fixed", 0), ("shrinks", 1)):
    l = ((1/SOL+M/1000)/(1/SOL+M0/1000))**(on/3); P = NonlinearProblem((M-Mo)/dt*s*r*dx+D/l**2*ufl.dot(ufl.grad(M), ufl.grad(s))*r*dx+hm/l*(M-ME)*s*r*ds, M, petsc_options_prefix=name, petsc_options={"snes_rtol": 1e-10, "ksp_type": "preonly", "pc_type": "lu"}); M.x.array[:] = Mo.x.array[:] = M0; W = [M0]
    for i in range(1, len(TIMES)): dt.value = TIMES[i]-TIMES[i-1]; P.solve(); assert P.solver.getConvergedReason() > 0; Mo.x.array[:] = M.x.array; W.append(fem.assemble_scalar(fM)/vol)
    c = np.interp(t*60, TIMES, W); i = t > 0; out[name] = dict(water_error=float(np.abs(c-w)[i].mean()/w[i].mean()), water_bias=float((c-w)[i].mean()/w[i].mean()), minutes=t.tolist(), water=c.tolist()); print("RESULT", name, out[name]["water_error"], out[name]["water_bias"])
json.dump(out, open("shrinkage.json", "w"))
