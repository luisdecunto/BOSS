"""FEniCSx: slow flow in the full gap (upper half), round, squares of second order for the speeds and of first order for the pressure, Newton. python squeeze_fx.py [N]"""
import sys
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from squeeze import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10; C = MPI.COMM_WORLD; m = mesh.create_rectangle(C, [[0, 0], [1, 1]], [4*N, N], mesh.CellType.quadrilateral); X0 = m.geometry.x.copy(); EL = basix.ufl.element; W = fem.functionspace(m, basix.ufl.mixed_element([EL("Lagrange", "quadrilateral", 2, shape=(2,)), EL("Lagrange", "quadrilateral", 1)])); V, _ = W.sub(0).collapse(); Vr, _ = W.sub(0).sub(0).collapse(); Vz, _ = W.sub(0).sub(1).collapse()
w = fem.Function(W); u, p = ufl.split(w); v, q = ufl.TestFunctions(W); k, n, cut, eps, sharp = (fem.Constant(m, float(a)) for a in (1, 1, 1, 1e-9, 1)); r = ufl.SpatialCoordinate(m)[0]; dx = ufl.dx(metadata=dict(quadrature_degree=6))          # lengths divided by R and by H/2, see force()
a = fem.Constant(m, 1.)          # 2 R / H: slope of the gap
def D(u): return u[0].dx(0), u[0]/r, a*u[1].dx(1), (a*u[0].dx(1)+u[1].dx(0))/2
def rate(u): d = D(u); return ufl.sqrt(2*(d[0]**2+d[1]**2+d[2]**2+2*d[3]**2)+eps**2)
g = rate(u); mu = k*ufl.conditional(ufl.gt(sharp*cut, g), 1., (g/cut)**(n-1)); d, e = D(u), D(v); div = lambda d: d[0]+d[1]+d[2]; F = (2*mu*(d[0]*e[0]+d[1]*e[1]+d[2]*e[2]+2*d[3]*e[3])-p*div(e)-q*div(d))*r*dx
top, zr, zz = fem.Function(V), fem.Function(Vr), fem.Function(Vz); W_ = fem.Constant(m, 1.); at = lambda S, f: fem.locate_dofs_geometrical(S, f); bcs = [fem.dirichletbc(zr, at((W.sub(0).sub(0), Vr), lambda x: np.isclose(x[0], 0)), W.sub(0).sub(0)), fem.dirichletbc(zz, at((W.sub(0).sub(1), Vz), lambda x: np.isclose(x[1], 0)), W.sub(0).sub(1)), fem.dirichletbc(top, at((W.sub(0), V), lambda x: np.isclose(x[1], 1)), W.sub(0))]; top.interpolate(lambda x: np.vstack([0*x[0], -1+0*x[0]]))
pr = NonlinearProblem(F, w, bcs=bcs, petsc_options_prefix="q", petsc_options={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "snes_rtol": 1e-10, "snes_atol": 1e-12, "snes_max_it": 60}); power = fem.form(mu*g**2*r*dx); xi = X0[:, 0]
def force(f, R, H, Wp):
    """speeds are divided by Wp/2 (each plate), lengths by R; so rates by Wp/(2R), forces by viscosity x Wp R / 2"""
    s = Wp/2/R; a.value = 2*R/H; k.value = 1.; n.value = f["n"]; cut.value = f["cut"]/s; sharp.value = 0. if f.get("pure") else 1.; eps.value = 1e-6*2*R/H; b = min(2*R/H, 60.); m.geometry.x[:, 0] = 1-((1+b)**(1-xi)-1)/b; pr.solve(); assert pr.solver.getConvergedReason() > 0, (f, R, H, Wp); return float(C.allreduce(fem.assemble_scalar(power), MPI.SUM)*2*np.pi*(H/2/R)*2*f["k"]*(s*R)*R/2)          # work of the friction in both halves / speed Wp
run(force, N, W.dofmap.index_map.size_global)
