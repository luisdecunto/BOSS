"""FEniCSx: vector potential (one component), polynomials of degree 3. python magnet_fx.py [CELL_SIZE_FACTOR]"""
import sys, time
import numpy as np, ufl
from dolfinx import fem, geometry
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from magnet import *
t0 = time.time(); rows, keep = [], {}
for d in sorted({c[0] for c in CASES}):
    g = mesh(d, "wire.msh", float(sys.argv[1]) if len(sys.argv) > 1 else 1.); D = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2); g.finalize(); m, ct, ft = D.mesh, D.cell_tags, D.facet_tags; V = fem.functionspace(m, ("Lagrange", 3)); Q = fem.functionspace(m, ("DG", 0)); nu = fem.Function(Q); dx = ufl.Measure("dx", m, subdomain_data=ct); u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    J = .5/fem.assemble_scalar(fem.form(fem.Constant(m, 1.)*dx(2))); bc = fem.dirichletbc(0., fem.locate_dofs_topological(V, 1, ft.find(1)), V); x, y = line_points(d); P = np.c_[x+1e-9, y, 0*x]; tree = geometry.bb_tree(m, 2); hit = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(tree, P), P); cells = np.array([hit.links(i)[0] for i in range(len(P))])
    for mu in [c[1] for c in CASES if c[0] == d]:
        nu.x.array[:] = 1; nu.x.array[ct.find(3)] = 1/mu; a = LinearProblem(nu*ufl.dot(ufl.grad(u), ufl.grad(v))*dx, J*v*dx(2), bcs=[bc], petsc_options_prefix="a", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}).solve()
        W = fem.functionspace(m, ("DG", 2, (2,))); b = fem.Function(W); b.interpolate(fem.Expression(ufl.as_vector([a.dx(1), -a.dx(0)]), W.element.interpolation_points)); B = b.eval(P, cells); wire = -2*J*fem.assemble_scalar(fem.form(a.dx(1)*dx(2)))          # force = current x Bx, upwards; the pull towards the iron is its opposite
        rows.append(dict(d=d, mu=mu, wire=wire, iron=stress(x, B[:, 0], B[:, 1]), bx=B[:, 0], by=B[:, 1]))
        if d == 2.:                                         # for the picture
            X, Y = np.meshgrid(np.linspace(0, 7, 281), np.linspace(-4, 7, 441)); q = np.c_[X.ravel()+1e-7, Y.ravel()+1e-7, 0*X.ravel()]; h = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(tree, q), q); c = np.array([h.links(i)[0] for i in range(len(q))]); keep[f"a{mu:g}"] = a.eval(q, c).reshape(X.shape); keep[f"b{mu:g}"] = np.linalg.norm(b.eval(q, c), axis=1).reshape(X.shape)
n = len(a.x.array); np.savez_compressed("fields_magnet.npz", **keep); judge(rows, time.time()-t0, n)
