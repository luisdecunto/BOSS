"""FEniCSx: 9-node cells for the movement, 4-node for the pressure in the rubber; Newton with the air pressure as extra unknown and the height of the pole given. python balloon_fx.py [CELLS]"""
import sys, time
import basix.ufl, numpy as np, scipy.sparse.linalg as sl, ufl
from dolfinx import fem, mesh as dm
from mpi4py import MPI
from balloon import *
n = int(sys.argv[1]) if len(sys.argv) > 1 else 60; t0 = time.time(); xr, xz = mesh(n, 2); m = dm.create_rectangle(MPI.COMM_WORLD, [[0, 0], [1, 1]], [n, 2], dm.CellType.quadrilateral); X = m.geometry.x; X[:, 0] = np.interp(X[:, 0], np.linspace(0, 1, n+1), xr); X[:, 1] *= THICK; c = m.basix_cell()
W = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", c, 2, shape=(2,)), basix.ufl.element("Lagrange", c, 1)])); w, v, d = fem.Function(W), ufl.TestFunction(W), ufl.TrialFunction(W); u, p = ufl.split(w); r = ufl.SpatialCoordinate(m)[0]; dx = ufl.dx(metadata={"quadrature_degree": 6}); low = np.sort(dm.locate_entities_boundary(m, 1, lambda x: x[1] < 1e-9)); ds = ufl.ds(subdomain_data=dm.meshtags(m, 1, low, np.full(len(low), 1, "i4")))(1); air = fem.Constant(m, 0.)
F = ufl.Identity(2)+ufl.grad(u); C = F.T*F; th = 1+u[0]/r; mid = ufl.tr(C)/2; x_ = (((C[0, 0]-C[1, 1])/2)**2+C[0, 1]**2)/mid**2; J = ufl.det(F)*th; (V, mu), (Q, _) = W.sub(0).collapse(), W.sub(1).collapse(); mu = np.array(mu).reshape(-1, 2); P = V.tabulate_dof_coordinates()[:, :2]; top = np.where(P[:, 1] > THICK-1e-9)[0]; pole = mu[np.argmin(np.hypot(P[:, 0], P[:, 1]-THICK)), 1]
hold = np.r_[mu[(P[:, 0] > RAD-1e-9) & (np.abs(P[:, 1]-THICK/2) < 1e-9)].ravel(), mu[P[:, 0] < 1e-9, 0]]; N = len(w.x.array); free = np.setdiff1d(np.arange(N), hold); runs, keep = {}, dict(x=P)
def both(k):                                                # a**k+b**k of the two stretches in the plane; smooth also where they are equal (series there)
    y, q = k/2, ufl.sqrt(ufl.max_value(x_, .01)); return mid**y*ufl.conditional(ufl.lt(x_, .01), 2+y*(y-1)*x_+y*(y-1)*(y-2)*(y-3)/12*x_**2+y*(y-1)*(y-2)*(y-3)*(y-4)*(y-5)/360*x_**3, (1+q)**y+(1-q)**y);
for law, terms in LAWS.items():
    law_ = lambda T: sum(m_/a_*(J**(-a_/3)*(both(a_)+th**a_)-3) for m_, a_ in T); E = ufl.conditional(ufl.gt(r, RAD-RIM), law_(LAWS["neo"]), law_(terms))-p*(J-1)          # only the change of shape costs energy; p keeps the volume
    normal = J/th*ufl.inv(F).T*ufl.as_vector((0, -1)); ext = -ufl.dot(normal*th, ufl.split(v)[0])*r*ds          # push of the air on the lower face, follows the sheet
    R = ufl.derivative(E*r*dx, w, v)-air*ext; fR, fK, fP = fem.form(R), fem.form(ufl.derivative(R, w, d)), fem.form(-ext); o, shots = dict(height=[0.], pressure=[0.], stretch=[1.], radius=[1e4]), []
    def solve(x, h):
        for it in range(25):
            w.x.array[:], air.value = x[:-1], x[-1]; b = fem.assemble_vector(fR).array[free]; g = fem.assemble_vector(fP).array[free]; K = fem.assemble_matrix(fK).to_scipy().tocsr()[free][:, free].tocsc(); lu = sl.splu(K); y, z = lu.solve(-b), lu.solve(-g); i = int(np.searchsorted(free, pole)); dP = (h-x[pole]-y[i])/z[i]; s = y+dP*z; size = np.abs(s).max(); f = min(1., .5/size); x[free] += f*s; x[-1] += f*dP
            if not np.isfinite(size): return None
            if size < 1e-7: return x
        return None
    def record(x, h): U = x[mu]; lam, rad = read(P[top, 0], U[top, 0], U[top, 1]); o["height"].append(h); o["pressure"].append(x[-1]); o["stretch"].append(lam); o["radius"].append(rad); shots.append(U.astype("f4")); print(law, h, round(MMHG*x[-1], 1), round(lam, 3), round(rad/10, 3), flush=True); return lam
    path(np.zeros(N+1), solve, record)
    runs[law] = o; keep[law] = np.array(shots)
np.savez_compressed("fields_balloon.npz", nr=n, **keep); judge(runs, time.time()-t0, N)
