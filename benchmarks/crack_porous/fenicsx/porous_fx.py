"""FEniCSx: displacement quadratic, pore pressure linear, axisymmetric, implicit time steps, equal within a block, twice as long in the next. python porous_fx.py [CELL_SIZE_FACTOR]"""
import sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from porous import *
t0 = time.time(); g = mesh(float(sys.argv[1]) if len(sys.argv) > 1 else 1.); D = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2); g.finalize(); m, ft = D.mesh, D.facet_tags; c = m.basix_cell(); W = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", c, 2, shape=(2,)), basix.ufl.element("Lagrange", c, 1)])); (u, p), (v, s) = ufl.TrialFunctions(W), ufl.TestFunctions(W); w0 = fem.Function(W); u0, _ = ufl.split(w0); r = ufl.SpatialCoordinate(m)[0]; dt = fem.Constant(m, 1.); ds = ufl.ds(subdomain_data=ft)
e = lambda a: ufl.as_vector([a[0].dx(0), a[0]/r, a[1].dx(1), a[0].dx(1)+a[1].dx(0)]); div = lambda a: a[0].dx(0)+a[0]/r+a[1].dx(1); sg = lambda a: ufl.as_vector([LA*div(a)+2*G*e(a)[i] for i in range(3)]+[G*e(a)[3]])
a = (ufl.dot(sg(u), e(v))-p*div(v)-s*div(u)-dt*KAP*ufl.dot(ufl.grad(p), ufl.grad(s)))*r*ufl.dx; push = fem.Constant(m, 0.); L_ = fem.form(push*v[1]*r*ds(1)-s*div(u0)*r*ufl.dx); A_ = fem.form(a); on = lambda sub, V, tags: fem.locate_dofs_topological((W.sub(sub), V) if np.isscalar(sub) else (W.sub(0).sub(sub[1]), V), 1, np.concatenate([ft.find(q) for q in tags])); Vr, Vz, Q = W.sub(0).sub(0).collapse()[0], W.sub(0).sub(1).collapse()[0], W.sub(1).collapse()[0]; mp = np.ravel(W.sub(1).collapse()[1]); mz = np.ravel(W.sub(0).sub(1).collapse()[1])
face = fem.Function(Q); zero = lambda V: fem.Function(V); bcs = [fem.dirichletbc(zero(Vr), on((0, 0), Vr, [5]), W.sub(0).sub(0)), fem.dirichletbc(zero(Vz), on((0, 1), Vz, [2]), W.sub(0).sub(1)), fem.dirichletbc(zero(Q), on(1, Q, [3, 4]), W.sub(1)), fem.dirichletbc(face, on(1, Q, [1]), W.sub(1))]
Xz, Xp = Vz.tabulate_dof_coordinates(), Q.tabulate_dof_coordinates(); mid = mz[np.argmin(np.hypot(Xz[:, 0], Xz[:, 1]))]; ax = np.where((Xp[:, 0] < 1e-9) & (Xp[:, 1] < 1))[0]; ax = ax[np.argsort(Xp[ax, 1])]; crack = np.where((Xp[:, 1] < 1e-9) & (Xp[:, 0] < 1+1e-9))[0]; k = PETSc.KSP().create(); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); res = {}; keep = dict(x=Xp[:, 0], y=Xp[:, 1], cells=Q.dofmap.list)
for load in ("pull", "leak"):
    w0.x.array[:] = 0; push.value = float(load == "pull"); face.x.array[:] = float(load == "leak"); o = dict(w=[], q=[]); shots = []; it = int(np.argmin(np.abs(TIMES-3e-3)))
    for i, t in enumerate(TIMES):
        dt.value = BLOCKS[i]; A = assemble_matrix(A_, bcs=bcs); A.assemble(); k.setOperators(A); y = A.createVecRight(); full = assemble_matrix(A_); full.assemble()
        for _ in range(SUB):
            f_ = fem.assemble_vector(L_).array.copy(); b = f_.copy(); fem.apply_lifting(b, [A_], bcs=[bcs]); [q.set(b) for q in bcs]; k.solve(PETSc.Vec().createWithArray(b), y); w0.x.array[:] = y.array
        res_ = (full*y).array-f_
        o["w"].append(2*y.array[mid]); o["q"].append(-2*2*np.pi*res_[mp[crack]].sum()/dt.value); shots.append(y.array[mp].astype("f4"))          # flow through the faces = what is missing in the balance of their nodes
        if load == "leak" and i == it: o.update(z=Xp[ax, 1], p=y.array[mp[ax]], tp=t)
    res[load] = o; keep[load] = np.array(shots[::2])
np.savez_compressed("fields_porous.npz", t=TIMES[::2], **keep); judge(res, time.time()-t0, len(w0.x.array))
