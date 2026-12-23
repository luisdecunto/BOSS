"""FEniCSx: movement quadratic, pressure linear, triangles. python gel_fx.py [CELLS PER QUARTER TURN]"""
import sys, time
import basix.ufl, numpy as np, scipy.sparse.linalg as sl, ufl
from dolfinx import fem, mesh as dm
from mpi4py import MPI
from gel import *
t0 = time.time(); X, C = mesh(int(sys.argv[1]) if len(sys.argv) > 1 else 20); m = dm.create_mesh(MPI.COMM_WORLD, C.astype("i8"), basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)), X); W = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)), basix.ufl.element("Lagrange", "triangle", 1)])); (u, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W); w = fem.Function(W); u0, _ = ufl.split(w); kap, perm, dt, run = (fem.Constant(m, 1.) for _ in range(4)); dx = ufl.dx
e = lambda a: ufl.sym(ufl.grad(a)); T = lambda a: 2*G*e(a)+(kap-2*G/3)*ufl.div(a)*ufl.Identity(2); balance = ufl.inner(T(u), e(v))*dx-p*ufl.div(v)*dx
A = {"grow": fem.form(balance-perm*ufl.dot(ufl.grad(p), ufl.grad(q))*dx-ufl.div(u)*q.dx(0)*dx), "hold": fem.form(balance-dt*perm*ufl.dot(ufl.grad(p), ufl.grad(q))*dx-ufl.div(u)*q*dx)}; L = {"grow": fem.form(fem.Constant(m, 0.)*q*dx), "hold": fem.form(-ufl.div(u0)*q*dx)}
(V, a), (Q, b) = W.sub(0).collapse(), W.sub(1).collapse(); a, b = np.array(a).reshape(-1, 2), np.ravel(b); XV, XQ = V.tabulate_dof_coordinates().T[:2], Q.tabulate_dof_coordinates().T[:2]; (ux, uy, _), pf = far(XV), far(XQ)[2]
m.topology.create_connectivity(1, 2); edge = lambda k, S: fem.locate_dofs_geometrical(S, k); ring = lambda x: np.isclose(np.hypot(x[0], x[1]), R1, rtol=1e-2); fx = {}
for i in edge(ring, V): fx[a[i, 0]], fx[a[i, 1]] = ux[i], uy[i]
for i in edge(lambda x: (np.abs(x[1]) < 1e-12) & (x[0] > -1e-12), V): fx[a[i, 1]] = 0.
for i in edge(ring, Q): fx[b[i]] = pf[i]
opened = {b[i]: 0. for i in edge(lambda x: (np.abs(x[1]) < 1e-12) & (x[0] < 1e-12), Q)}; N = len(w.x.array)
def bounds(load): global D, val, free; f = {**fx, **opened} if load == "grow" else fx; D = np.array(sorted(f)); val = np.array([f[i] for i in D]); free = np.setdiff1d(np.arange(N), D)
face = np.where((np.abs(XV[1]) < 1e-12) & (XV[0] < 0))[0]; face = face[np.argsort(-XV[0, face])]; ahead = np.where((np.abs(XQ[1]) < 1e-12) & (XQ[0] > 0))[0]; ahead = ahead[np.argsort(XQ[0, ahead])]; out, keep = {"grow": {}, "hold": {}}, dict(x=XQ.T, tri=Q.dofmap.list)
def solver(load): M = fem.assemble_matrix(A[load]).to_scipy().tocsr()[free]; return sl.splu(M[:, free].tocsc()), M[:, D]@val
def step(load, S): f = fem.assemble_vector(L[load]).array[free]; z = np.zeros(N); z[D] = val; z[free] = S[0].solve(f-S[1]); w.x.array[:] = z
for k in KG:
    kap.value, perm.value = k, PERM(k)
    for load in ("grow", "hold"):
        w.x.array[:] = 0; bounds(load)
        if load == "grow": step(load, solver(load))
        else:                                               # sudden load, then implicit steps
            for h in BLOCKS:
                dt.value = h; S = solver(load); [step(load, S) for _ in range(SUB)]
        z = w.x.array; out[load][k] = dict(x=XV[0, face], uy=z[a[face, 1]], r=XQ[0, ahead], p=z[b[ahead]]); keep[f"{load}_{k:g}"] = z[b].copy(); print(load, k, 1/tip(XV[0, face], z[a[face, 1]], k), PAPER[k] if load == "grow" else EXACT(k), round(time.time()-t0), "s", flush=True)
np.savez_compressed("fields_gel.npz", **keep); judge(out, time.time()-t0, N)
