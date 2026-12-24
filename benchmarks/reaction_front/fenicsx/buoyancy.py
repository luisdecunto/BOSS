"""FEniCSx: the same front, but the liquid also moves because the product is a little lighter (Stokes flow with buoyancy). The front runs downwards, so this flow flattens it. A test whether the density explains the slow measured fronts. python buoyancy.py SIGN LAST
B = density jump * g * thickness**3 / (viscosity * diffusion). Density jump 8e-5 (Carey, Morris, Kolodner 1996 quote this measurement of Pojman et al. 1991), diffusion 2e-9 m2/s, water at 25 degrees, tube radius .88 mm = 8.8 thicknesses."""
import sys, time, json
import numpy as np, scipy.sparse.linalg as sl, ufl, basix.ufl as bu
from dolfinx import fem, mesh
from mpi4py import MPI
from front import box, measured
class Tube:
    """steady front with the liquid moved by its own differences in density; lengths / front thickness, speeds / front speed. B = density jump * g * thickness**3 / (viscosity * diffusion)"""
    def __init__(s, A, H, nr, nz):
        m = mesh.create_rectangle(MPI.COMM_WORLD, [[-H, 0], [H, A]], [nz, nr], mesh.CellType.quadrilateral); c = m.basix_cell(); W = s.W = fem.functionspace(m, bu.mixed_element([bu.element("Lagrange", c, 2, shape=(2,)), bu.element("Lagrange", c, 1), bu.element("Lagrange", c, 2)]))
        w, t = fem.Function(W), ufl.TestFunction(W); u, p, C = ufl.split(w); a, q, b = ufl.split(t); z, r = ufl.SpatialCoordinate(m); s.w, s.A, s.B, s.v = w, A, fem.Constant(m, 0.), fem.Constant(m, 1.); R = 2*C**2*(1-C); g = ufl.grad; dx = ufl.dx(metadata={"quadrature_degree": 6})
        div = lambda k: k[0].dx(0)+k[1].dx(1)+k[1]/r; F = (ufl.inner(g(u), g(a))+u[1]*a[1]/r**2-p*div(a)+s.B*C*a[0]-q*div(u))*r*dx+(ufl.dot(g(C), g(b))+(u[0]-s.v)*C.dx(0)*b+u[1]*C.dx(1)*b-R*b)*r*dx
        s.F, s.J, s.Fv = fem.form(F), fem.form(ufl.derivative(F, w)), fem.form(-C.dx(0)*b*r*dx); s.amount = fem.assemble_vector(fem.form(b*r*dx)).array.copy(); s.made = fem.form(2*R*r/A**2*dx)
        P2, uz = W.sub(2).collapse(), W.sub(0).sub(0).collapse(); s.iC, s.iu = np.ravel(P2[1]), np.ravel(uz[1]); s.X, s.Xu = P2[0].tabulate_dof_coordinates()[:, :2], uz[0].tabulate_dof_coordinates()[:, :2]; ir = np.ravel(W.sub(0).sub(1).collapse()[1]); Xr = W.sub(0).sub(1).collapse()[0].tabulate_dof_coordinates()[:, :2]; ip = np.ravel(W.sub(1).collapse()[1])
        end = lambda X: np.abs(np.abs(X[:, 0])-H) < 1e-9; wall = lambda X: X[:, 1] > A-1e-9; fix = np.r_[s.iC[end(s.X)], s.iu[end(s.Xu) | wall(s.Xu)], ir[end(Xr) | wall(Xr) | (Xr[:, 1] < 1e-9)], ip[:1]]; s.free = np.setdiff1d(np.arange(len(w.x.array)), fix)
        w.x.array[s.iC] = 1/(1+np.exp(np.clip(s.X[:, 0], -500, 500))); e = s.X[:, 0]; w.x.array[s.iC[e < -H+1e-9]] = 1; w.x.array[s.iC[e > H-1e-9]] = 0; s.M = s.amount@w.x.array; s.e = 0.
    def solve(s, E, B=0.):
        x = s.w.x.array; x[s.iu] += 2*(E-s.e)*(1-s.Xu[:, 1]**2/s.A**2); s.e = E; s.B.value = B
        for k in range(30):
            f = s.free; b = -fem.assemble_vector(s.F).array[f]; g = fem.assemble_vector(s.Fv).array[f]; J = fem.assemble_matrix(s.J).to_scipy().tocsr()[f][:, f]; lu = sl.splu(J.tocsc()); y, h = lu.solve(b), lu.solve(g); a = s.amount[f]; dv = (a@y-(s.M-s.amount@x))/(a@h); d = y-dv*h; x[f] += d; s.v.value += dv
            if np.abs(d).max() < 1e-7 and abs(dv) < 1e-7: break
        else: raise SystemExit(f"no steady front, flow {E}")
        made = fem.assemble_scalar(s.made); assert abs(made-(float(s.v.value)-E)) < 5e-3*max(1, made), (made, float(s.v.value)-E); return float(s.v.value)
sign, last = map(float, sys.argv[1:3]); A, B = 8.8, 8e-5*9.81*(.88e-3/8.8)**3/(.9e-6*2e-9); t0 = time.time(); H = box(A, last); T = Tube(A, H, 13, round(2*H)); T.solve(0.); flow, front = [], []
for b in np.linspace(0, B, 9)[1:]: v = T.solve(0., b)
for e in np.arange(.25, last+.1, .25): flow.append(sign*e); front.append(T.solve(sign*e, B)); print(A, B, flow[-1], front[-1], round(time.time()-t0), "s", flush=True)
M = [(e, v) for a, e, v in measured() if a == A and e*sign > 0 and abs(e) <= last]; o = np.argsort(flow); f = np.interp([e for e, v in M], np.array(flow)[o], np.array(front)[o]); r = dict(B=B, flow=flow, front=front, relative=float(np.mean([a-e for a, (e, v) in zip(f, M)])), measured=float(np.mean([v-e for e, v in M])), points=len(M), unknowns=len(T.w.x.array), wall=time.time()-t0); print("RESULT", {k: v for k, v in r.items() if k not in ("flow", "front")}); json.dump(r, open(f"buoyancy_{'with' if sign > 0 else 'against'}.json", "w"))
