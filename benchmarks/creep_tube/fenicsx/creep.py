"""FEniCSx: creep of a thick tube under pressure (1D in the radius). The creep strain is stored at the integration points and advanced in time by the midpoint rule.
Two integration points per cell only: creep keeps the volume, and with more points the stress wiggles from point to point. python creep.py CELLS"""
import json, sys, time
import basix, basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix, LinearProblem
from mpi4py import MPI
import creep_exact as ex
n = int(sys.argv[1]); t0 = time.time(); m = mesh.create_interval(MPI.COMM_WORLD, n, [1., 2.]); V = fem.functionspace(m, ("Lagrange", 2)); r = ufl.SpatialCoordinate(m)[0]; md = dict(quadrature_degree=2, quadrature_scheme="default"); dx = ufl.dx(metadata=md); qe = basix.ufl.quadrature_element("interval", value_shape=(3,), degree=2); Q = fem.functionspace(m, qe); ec = fem.Function(Q)
la, mu = ex.E*ex.NU/(1+ex.NU)/(1-2*ex.NU), ex.E/2/(1+ex.NU); u_, w = ufl.TrialFunction(V), ufl.TestFunction(V); eps = lambda v: ufl.as_vector([v.dx(0), v/r, 0]); C = lambda e: la*(e[0]+e[1]+e[2])*ufl.as_vector([1, 1, 1])+2*mu*e; one = fem.Constant(m, 1.); fi = mesh.locate_entities_boundary(m, 0, lambda x: np.isclose(x[0], 1.)); ds = ufl.ds(m, subdomain_data=mesh.meshtags(m, 0, fi, np.ones(len(fi), np.int32)))
u = fem.Function(V); lp = LinearProblem(ufl.dot(C(eps(u_)), eps(w))*r*dx, ex.PR*w*r*ds(1)+ufl.dot(C(ec), eps(w))*r*dx, u=u, petsc_options_prefix="c_", petsc_options=dict(ksp_type="preonly", pc_type="lu")); pts = basix.make_quadrature(basix.CellType.interval, 2)[0]; sg = fem.Expression(C(eps(u)-ec), pts); cells = np.arange(m.topology.index_map(1).size_local, dtype=np.int32); xq = fem.Expression(ufl.as_vector([r]), pts).eval(m, cells).ravel()
def stress(): lp.solve(); return sg.eval(m, cells).reshape(-1, 3)
def rate(s): d = s-s.mean(1, keepdims=True); q = np.sqrt(1.5*(d**2).sum(1)); return 1.5*ex.A*(q**(ex.N-1))[:, None]*d, q
s = stress(); o = np.argsort(xq); T, H, U = [0.], [s[o, 1].tolist()], [u.x.array[np.argmin(V.tabulate_dof_coordinates()[:, 0])]]; t, k = 0., 0
while t < ex.TEND*(1-1e-12):
    f, q = rate(s); dt = min(.4*4*(1+ex.NU)/(3*ex.E*ex.N*ex.A*q.max()**(ex.N-1)), ex.TEND-t); old = ec.x.array.copy(); ec.x.array[:] = old+dt/2*f.ravel(); g, _ = rate(stress()); ec.x.array[:] = old+dt*g.ravel(); s = stress(); t += dt; k += 1; T.append(t); H.append(s[o, 1].tolist()); U.append(float(u.x.array[np.argmin(V.tabulate_dof_coordinates()[:, 0])]))
x = xq[o]; v = (U[-1]-U[-6])/(T[-1]-T[-6]); res = dict(speed=v, speed_exact=float(ex.speed(1.)), hoop_error=float(np.abs(np.array(H[-1])/ex.st(x)-1).max()), elastic_error=float(np.abs(np.array(H[0])/ex.lame_t(x)-1).max()), steps=k, wall=time.time()-t0, t=T, r=x.tolist(), hoop=H, u=U); json.dump(res, open(f"creep_{n}.json", "w")); print("RESULT", {a: b for a, b in res.items() if not isinstance(b, list)}, v/ex.speed(1.)-1)
