"""The stress in the cracked L, really calculated: a bracket whose ends are sheared against each other, out of the plane of the picture (FEniCSx). Then the stress is the gradient of one displacement, and it is highest at the tip of the crack.
python stress.py      writes the crack and the stress / stress far from it (stress.npz)"""
import gmsh, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
W, A = 23., 120.                                             # width of the stroke; both arms longer than in the letter, so that their ends do not disturb the picture
PATH = ((28.5, 28.5), (21.8, 20), (19.4, 20), (13.6, 13.6))          # corners of the crack; the inner corner of the L is at (23, 23)
def cut(q, w0=6., w1=.5): q = np.array(q, float); d = np.gradient(q, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; t = np.linspace(w0/2, w1/2, len(q))[:, None]; return np.r_[q+n*t, (q-n*t)[::-1]]
q = cut(PATH); tip = PATH[-1]; gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
def poly(P): k = [o.addPoint(*p, 0) for p in P]; return (2, o.addPlaneSurface([o.addCurveLoop([o.addLine(k[i], k[(i+1) % len(k)]) for i in range(len(k))])]))
o.cut([poly([(0, 0), (A, 0), (A, W), (W, W), (W, A), (0, A)])], [poly(q)]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1); f = gmsh.model.mesh.field; f.add("MathEval", 1); f.setString(1, "F", f"Min(1.1,.08+.07*Sqrt((x-{tip[0]})^2+(y-{tip[1]})^2))"); f.setAsBackgroundMesh(1)
for k in ("ExtendFromBoundary", "FromPoints", "FromCurvature"): gmsh.option.setNumber("Mesh.MeshSize"+k, 0)
gmsh.model.mesh.generate(2); m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize()
V = fem.functionspace(m, ("Lagrange", 2)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); one = fem.Function(V); one.x.array[:] = 1; bc = [fem.dirichletbc(fem.Function(V), fem.locate_dofs_geometrical(V, lambda x: x[1] > A-1e-6)), fem.dirichletbc(one, fem.locate_dofs_geometrical(V, lambda x: x[0] > A-1e-6))]; lu = {"ksp_type": "preonly", "pc_type": "lu"}
U = petsc.LinearProblem(ufl.inner(ufl.grad(u), ufl.grad(v))*ufl.dx, fem.Constant(m, 0.)*v*ufl.dx, bcs=bc, petsc_options_prefix="e_", petsc_options=lu).solve(); Q = fem.functionspace(m, ("Lagrange", 1)); a, b = ufl.TrialFunction(Q), ufl.TestFunction(Q); g = ufl.grad(U)
s = petsc.LinearProblem(a*b*ufl.dx, ufl.sqrt(ufl.inner(g, g))*b*ufl.dx, petsc_options_prefix="q_", petsc_options=lu).solve(); X = Q.tabulate_dof_coordinates()[:, :2]; z = s.x.array/np.median(s.x.array[X[:, 0] > 100]); np.savez_compressed("stress.npz", x=X, tri=Q.dofmap.list, stress=z, crack=q); print( [round(float(np.percentile(z[np.abs(np.hypot(*(X-tip).T)-r) < .15*r], 50)), 2) for r in (1, 2, 4, 7, 11)])
