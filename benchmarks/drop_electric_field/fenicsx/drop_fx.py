"""FEniCSx: electric potential (cubic), then slow flow of both liquids (quadratic with bubble, pressure free to jump), pulled by the electric stress on the surface. python drop_fx.py"""
import time
import basix.ufl, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from drop import *
D = gio.read_from_msh("drop.msh", MPI.COMM_WORLD, 0, 2); m, ct, ft = D.mesh, D.cell_tags, D.facet_tags; dx, ds, dS = ufl.Measure("dx", m, subdomain_data=ct), ufl.Measure("ds", m, subdomain_data=ft), ufl.Measure("dS", m, subdomain_data=ft); X = ufl.SpatialCoordinate(m); r, n = X[0], ufl.FacetNormal(m); out, keep = {}, {}; GAM = 1e7; lu = dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")
Z = fem.functionspace(m, ("DG", 0)); F = fem.functionspace(m, ("Lagrange", 3)); T = "triangle"; el = basix.ufl.enriched_element([basix.ufl.element("Lagrange", T, 2), basix.ufl.element("Bubble", T, 3)]); W = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.blocked_element(el, shape=(2,)), basix.ufl.element("DG", T, 1)])); vec = fem.functionspace(m, ("Lagrange", 2, (2,)))
def both(a): f = fem.Function(Z); f.x.array[:] = 1; f.x.array[ct.find(1)] = a; return f
where = lambda t: fem.locate_dofs_topological(F, 1, ft.find(t))
for name, c in CASES.items():
    t0 = time.time(); R, S, M = map(both, c); u, v = ufl.TrialFunction(F), ufl.TestFunction(F); g = fem.Function(F); g.interpolate(lambda x: -x[1])
    phi = LinearProblem(R*ufl.dot(ufl.grad(u), ufl.grad(v))*r*dx, fem.Constant(m, 0.)*v*dx, bcs=[fem.dirichletbc(g, where(4)), fem.dirichletbc(0., where(5), F)], petsc_options_prefix="phi", petsc_options=lu).solve(); E = -ufl.grad(phi)
    pull = -(ufl.dot(S*(ufl.outer(E, E)-ufl.dot(E, E)/2*ufl.Identity(2)), n)("+")+ufl.dot(S*(ufl.outer(E, E)-ufl.dot(E, E)/2*ufl.Identity(2)), n)("-")); N = X/ufl.sqrt(ufl.dot(X, X))          # force of the field on the surface; outward direction
    (u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); e = lambda w: ufl.sym(ufl.grad(w)); div = lambda w: ufl.div(w)+w[0]/r
    a = (2*M*(ufl.inner(e(u), e(v))+u[0]*v[0]/r**2)-p*div(v)-q*div(u))*r*dx+GAM*ufl.dot(u, N)("+")*ufl.dot(v, N)("+")*r("+")*dS(3); L = ufl.dot(pull, v("+"))*r("+")*dS(3)
    def side(i, t): q = fem.locate_dofs_topological(W.sub(0).sub(i), 1, ft.find(t)); return fem.dirichletbc(0., q, W.sub(0).sub(i))
    w = LinearProblem(a, L, bcs=[side(0, 6), side(1, 5)], petsc_options_prefix="flow", petsc_options=lu).solve(); U = fem.Function(vec); U.interpolate(fem.Expression(w.sub(0), vec.element.interpolation_points)); x = vec.tabulate_dof_coordinates()[:, :2]; z = U.x.array.reshape(-1, 2); i = np.flatnonzero(np.abs(np.hypot(*x.T)-1) < 1e-6); t = np.arctan2(x[i, 0], x[i, 1])
    # what holds the surface in place: the penalty force is the pull of field and liquids together. Its P2 part by integrals over the surface
    un = ufl.dot(w.sub(0), N)("+"); P2 = lambda s: (3*(X[1]/ufl.sqrt(ufl.dot(X, X)))**2-1)/2; J = lambda f: fem.assemble_scalar(fem.form(f*r("+")*dS(3))); part = 5*J(GAM*un*P2(0)("+")); I = fem.assemble_scalar(fem.form(-phi.dx(1)*r*dx(1)))/fem.assemble_scalar(fem.form(r*dx(1)+0*r*dx(2)))
    out[name] = judge(c, x, z, t, z[i, 0]*np.cos(t)-z[i, 1]*np.sin(t), part, I, len(w.x.array), time.time()-t0); ph = fem.Function(fem.functionspace(m, ("Lagrange", 2))); ph.interpolate(phi); keep.update({name+"_u": z.copy(), name+"_phi": ph.x.array.copy()})
store(out); np.savez("fields.npz", x=x, t=vec.dofmap.list, **keep)
