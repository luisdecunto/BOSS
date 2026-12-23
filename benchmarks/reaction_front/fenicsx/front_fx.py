"""FEniCSx: the steady front directly. Unknown are the concentration and the front speed (Newton); the flow is raised in small steps. python front_fx.py"""
import time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from front import *
t0 = time.time(); keep, big = {}, 0
class Tube:
    def __init__(s, A, H, nr, nz):
        global big
        m = mesh.create_rectangle(MPI.COMM_WORLD, [[-H, 0], [H, A]], [nz, nr], mesh.CellType.quadrilateral); V = s.V = fem.functionspace(m, ("Lagrange", 2)); s.A, C, w, d = A, fem.Function(V), ufl.TestFunction(V), ufl.TrialFunction(V); z, r = ufl.SpatialCoordinate(m); s.E, s.v = fem.Constant(m, 0.), fem.Constant(m, 1.); s.C = C; big = max(big, len(C.x.array)); R = 2*C**2*(1-C)
        F = (ufl.dot(ufl.grad(C), ufl.grad(w))+(s.E*2*(1-r**2/A**2)-s.v)*C.dx(0)*w-R*w)*r*ufl.dx; s.F, s.J, s.Fv = fem.form(F), fem.form(ufl.derivative(F, C, d)), fem.form(-C.dx(0)*w*r*ufl.dx); s.amount = fem.assemble_vector(fem.form(w*r*ufl.dx)).array.copy(); s.made = fem.form(2*R*r/A**2*ufl.dx); X = s.X = V.tabulate_dof_coordinates(); s.free = np.where(np.abs(np.abs(X[:, 0])-H) > 1e-9)[0]; C.interpolate(lambda x: 1/(1+np.exp(np.clip(x[0], -500, 500)))); C.x.array[X[:, 0] < -H+1e-9] = 1; C.x.array[X[:, 0] > H-1e-9] = 0; s.M = s.amount@C.x.array
    def solve(s, E):
        s.E.value = E
        for k in range(25):                                 # Newton for concentration and speed; the amount of product in the box stays fixed, which holds the front in place
            f = s.free; b = -fem.assemble_vector(s.F).array[f]; g = fem.assemble_vector(s.Fv).array[f]; J = fem.assemble_matrix(s.J).to_scipy().tocsr()[f][:, f]; lu = sl.splu(J.tocsc()); x, y = lu.solve(b), lu.solve(g); a = s.amount[f]; dv = (a@x-(s.M-s.amount@s.C.x.array))/(a@y); d = x-dv*y; s.C.x.array[f] += d; s.v.value += dv
            if np.abs(d).max() < 1e-8 and abs(dv) < 1e-8: break
        else: raise SystemExit(f"no steady front, flow {E}")
        made = fem.assemble_scalar(s.made); assert abs(made-(float(s.v.value)-E)) < 1e-3*made, ("balance", E, made, float(s.v.value)-E); return float(s.v.value)
T = Tube(1., 20., 2, 120); still = T.solve(0.); A, E = NARROW; T = Tube(A, box(A, E), 4, 200)
for e in np.linspace(0, E, 13): thin = T.solve(e)
out = dict(still=still, narrow=thin-E, narrow_exact=float(mixing(A, E)), tubes={}); print(out, flush=True)
for A in TUBES:
    r = {}
    for sign in (-1, 1):
        L = sorted([e for e in FLOW if e*sign >= 0], key=abs); H = box(A, L[-1]); T = Tube(A, H, max(8, round(A*2.5)), round(2*H/.6))
        for e in L:
            r[float(e)] = T.solve(e)
            if A == 8.8 and float(e) in (-10., -5., -2.5, 0., 2.5, 5.): keep[f"C{e:g}"], keep[f"X{e:g}"] = T.C.x.array.copy(), T.X[:, :2].copy()
    out["tubes"][f"{A:g}"] = dict(flow=sorted(r), front=[r[e] for e in sorted(r)]); print(A, {e: round(r[e], 3) for e in sorted(r)}, round(time.time()-t0), "s", flush=True)
M = measured()
for A in TUBES:
    q = out["tubes"][f"{A:g}"]; P = [(e, v) for a, e, v in M if a == A and e != 0]; rel = np.array([v-e for e, v in P]); sim = np.array([np.interp(e, q["flow"], q["front"])-e for e, v in P]); up = np.array([e > 0 for e, v in P])
    for n, k in (("against", ~up), ("with", up)): out[f"{n}_{A:g}"], out[f"{n}_{A:g}_measured"], out[f"{n}_{A:g}_scatter"], out[f"{n}_{A:g}_points"] = sim[k].mean(), rel[k].mean(), float(np.sqrt(np.mean((rel[k]-sim[k])**2))/rel[k].mean()), int(k.sum())
for A, E in SAME: q = out["tubes"][f"{A:g}"]; out[f"front_{A:g}_{E:g}"] = float(np.interp(E, q["flow"], q["front"]))
np.savez_compressed("fields_front.npz", **keep); save(dict(out, unknowns=big, wall=time.time()-t0))
