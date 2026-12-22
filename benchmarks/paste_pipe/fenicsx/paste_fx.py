"""FEniCSx: flow along the pipe or duct, solved on a quarter of the cross-section with quadratic cells. python paste_fx.py CELLS REFINEMENTS
Newton's method fails on a yield stress if only the speed is unknown. Here the direction of the stress is updated on its own at every integration point (primal-dual Newton, as in image denoising).
The shear rate g is replaced by sqrt(g^2+eps^2), eps goes down to 1e-7."""
import json, sys, time
import basix, basix.ufl, gmsh, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from paste import *
n_ = int(sys.argv[1]); EPS = 10.**-np.arange(0, 7.1, .5)
def disc(h):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; d = o.addDisk(0, 0, 0, 1, 1); b = o.addRectangle(0, 0, 0, 2, 2); o.intersect([(2, d)], [(2, b)]); o.synchronize(); gmsh.model.addPhysicalGroup(2, [t for _, t in gmsh.model.getEntities(2)], 1); gmsh.option.setNumber("Mesh.MeshSizeMax", h); gmsh.option.setNumber("Mesh.MeshSizeMin", h); gmsh.model.mesh.generate(2); gmsh.model.mesh.setOrder(2); m = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh; gmsh.finalize(); return m
class Flow:
    def __init__(s, m, wall, grad):
        c = m.basix_cell(); s.V = V = fem.functionspace(m, ("Lagrange", 2)); s.u = fem.Function(V); a, v = ufl.TrialFunction(V), ufl.TestFunction(V); qe = lambda sh: basix.ufl.quadrature_element(c, value_shape=sh, degree=3); s.A, s.t = fem.Function(fem.functionspace(m, qe((2, 2)))), fem.Function(fem.functionspace(m, qe((2,)))); dx = ufl.dx(metadata=dict(quadrature_degree=3, quadrature_scheme="default")); pts = basix.make_quadrature(m.basix_cell(), 3)[0]
        s.a, s.L = fem.form(ufl.dot(ufl.dot(s.A, ufl.grad(a)), ufl.grad(v))*dx), fem.form(grad*v*ufl.dx-ufl.dot(s.t, ufl.grad(v))*dx); s.bc = fem.dirichletbc(np.float64(0), fem.locate_dofs_geometrical(V, wall), V); s.g = fem.Expression(ufl.grad(s.u), pts); s.cells = np.arange(m.topology.index_map(2).size_local, dtype=np.int32); s.q = fem.form(4*s.u*ufl.dx); s.k = k = PETSc.KSP().create(); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps")
    def grad(s): return s.g.eval(s.V.mesh, s.cells).reshape(-1, 2)
    def __call__(s, ty, n):
        S, dS = lambda x: ty+x**n, lambda x: n*x**(n-1); s.u.x.array[:] = 0; g = s.grad(); w = 0*g; its = 0; fixed = s.bc.dof_indices()[0]
        for e in EPS:
            for it in range(60):
                N = np.sqrt((g*g).sum(1)+e*e); wg = w[:, :, None]*g[:, None, :]/N[:, None, None]; wg = (wg+wg.transpose(0, 2, 1))/2; A = (S(N)/N)[:, None, None]*(np.eye(2)-wg)+dS(N)[:, None, None]*wg; s.A.x.array[:] = A.ravel(); s.t.x.array[:] = ((S(N)/N)[:, None]*g).ravel(); b = fem.assemble_vector(s.L).array.copy(); b[fixed] = 0
                K = assemble_matrix(s.a, bcs=[s.bc]); K.assemble(); s.k.setOperators(K); y = K.createVecRight(); s.k.solve(PETSc.Vec().createWithArray(b), y); s.u.x.array[:] += y.array; its += 1; g0, g = g, s.grad(); d = g-g0; w = w+(d-w*((g0*d).sum(1)/N)[:, None])/N[:, None]-(w-g0/N[:, None]); w /= np.maximum(1, np.linalg.norm(w, axis=1))[:, None]; small = np.abs(y.array).max() < 1e-9*max(np.abs(s.u.x.array).max(), 1e-7)
                if small: break
            else: return fem.assemble_scalar(s.q), its, False, s.u.x.array.copy()
        return fem.assemble_scalar(s.q), its, True, s.u.x.array.copy()
t0 = time.time(); keep, res = {}, {}
P = Flow(disc(1/n_), lambda x: np.hypot(x[0], x[1]) > 1-1e-6, G); X = P.V.tabulate_dof_coordinates()
for name, (ty, n) in FLUIDS.items():
    Q, it, ok, u = P(ty, n); ex = speed(np.hypot(X[:, 0], X[:, 1]), ty, n); res[name] = dict(flow=Q, exact=flow(ty, n), error=Q/flow(ty, n)-1, speed_error=float(np.abs(u-ex).max()/ex.max()), newton=it, ok=ok); keep[name] = u; print("RESULT", name, res[name], flush=True)
np.savez_compressed("fields_pipe.npz", X=X, **keep)
wall = lambda x: np.isclose(x[0], 1) | np.isclose(x[1], 1); m = mesh.create_unit_square(MPI.COMM_WORLD, n_, n_); D = Flow(m, wall, 1.); meshes = []
for _ in range(int(sys.argv[2])):                             # close to the stop the paste shears only in a thin band: split the cells there
    Q, it, ok, u = D(.515, 1.); g = np.linalg.norm(D.grad(), axis=1).reshape(len(D.cells), -1).max(1); hc = m.h(2, D.cells); jump = g*hc; pick = np.sort(np.argsort(jump)[::-1][:int(.3*len(jump))]).astype(np.int32); m.topology.create_connectivity(2, 1); m.topology.create_connectivity(1, 2); m.topology.create_entities(1); m = mesh.refine(m, mesh.compute_incident_entities(m.topology, pick, 2, 1), partitioner=None)[0]; D = Flow(m, wall, 1.); meshes.append(len(D.cells)); print("cells", meshes[-1], "flow at 0.515", Q, flush=True)
Y = D.V.tabulate_dof_coordinates(); duct, fd = [], {}
for ty in DUCT: Q, it, ok, u = D(ty, 1.); duct.append(dict(yield_stress=ty, flow=Q, top=float(u.max()), newton=it, ok=ok)); fd[f"{ty:g}"] = u; print("RESULT duct", duct[-1], flush=True)
V_ = Flow(mesh.create_unit_square(MPI.COMM_WORLD, 20, 20), wall, 1.); ys = np.r_[np.linspace(0, .5, 26), .51, .52, .53, .54]; np.savez_compressed("fields_video.npz", X=V_.V.tabulate_dof_coordinates(), ty=ys, u=np.array([V_(y, 1.)[3] for y in ys], "f4"))          # pictures only
lo, hi = .5, .54                                              # yield stress at which it stops: fastest speed below 1e-5 of the speed without yield stress
while hi-lo > 2e-4: mid = (lo+hi)/2; Q, it, ok, u = D(mid, 1.); lo, hi = (mid, hi) if u.max() > 1e-5*duct[0]["top"] else (lo, mid); print("stop", mid, u.max(), it, ok, flush=True)
np.savez_compressed("fields_duct.npz", X=Y, **fd); r = dict(pipe=res, duct=duct, stops=(lo+hi)/2, stops_exact=float(STOP), newtonian=newtonian_duct(), unknowns=len(D.u.x.array), cells=meshes, wall=time.time()-t0); json.dump(r, open(f"paste_{n_}.json", "w")); print("RESULT stops", r["stops"], STOP, r["stops"]/STOP-1, "newtonian", duct[0]["flow"]/newtonian_duct()-1, "wall", r["wall"])
