"""FEniCSx: bricks, speeds of second order, pressure of first order, pressure correction in steps (second order in time, form that keeps the energy). mpirun -n 4 python swirl_fx.py N"""
import sys
import basix.ufl, ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc
from swirl import *
N = int(sys.argv[1]); C = MPI.COMM_WORLD; t0 = time.time(); m = mesh.create_box(C, [[0, 0, 0], [np.pi]*3], [N]*3, mesh.CellType.hexahedron); el = basix.ufl.element; V, S, Q = (fem.functionspace(m, e) for e in (el("Lagrange", "hexahedron", 2, shape=(3,)), el("Lagrange", "hexahedron", 2), el("Lagrange", "hexahedron", 1))); dt = float(OUT/np.ceil(OUT/(.9*np.pi/N/2))); u0, u1, us, un = (fem.Function(V) for _ in range(4)); p, phi = fem.Function(Q), fem.Function(Q); u, v, a, b, r, q = ufl.TrialFunction(V), ufl.TestFunction(V), ufl.TrialFunction(S), ufl.TestFunction(S), ufl.TrialFunction(Q), ufl.TestFunction(Q); dx = ufl.dx(metadata=dict(quadrature_degree=5)); g, inner = ufl.grad, ufl.inner; first = fem.Constant(m, 1.); c = 2*u1-u0
side = [fem.locate_dofs_topological(V.sub(i), 2, mesh.locate_entities_boundary(m, 2, lambda x, i=i: np.isclose(x[i], 0) | np.isclose(x[i], np.pi))) for i in range(3)]; bcs = [fem.dirichletbc(PETSc.ScalarType(0), side[i], V.sub(i)) for i in range(3)]; u1.interpolate(lambda x: np.stack(START(*x))); u0.x.array[:] = u1.x.array; nu = 1/RE
LEFT = fem.form(inner(1.5*u/dt, v)*dx+nu*inner(g(u), g(v))*dx+.5*(inner(ufl.dot(g(u), c), v)-inner(ufl.dot(g(v), c), u))*dx); RIGHT = fem.form(inner((2*u1-.5*u0)/dt, v)*dx+p*ufl.div(v)*dx); Ap = petsc.assemble_matrix(fem.form(inner(g(r), g(q))*dx)); Ap.assemble(); Mp = petsc.assemble_matrix(fem.form(r*q*dx)); Mp.assemble(); Mv = petsc.assemble_matrix(fem.form(inner(u, v)*dx), bcs=bcs); Mv.assemble(); DIV, PRE, FIX = fem.form(-1.5/dt*ufl.div(us)*q*dx), fem.form(ufl.div(us)*q*dx), fem.form(inner(us-dt/1.5*g(phi), v)*dx)
def solver(A, t, pc, **o):
    k = PETSc.KSP().create(C); k.setOperators(A); k.setType(t); k.getPC().setType(pc); k.setTolerances(rtol=1e-8, atol=1e-12, max_it=500); k.setInitialGuessNonzero(True)
    if pc == "hypre": k.getPC().setHYPREType("boomeramg")
    return k
null = PETSc.NullSpace().create(constant=True, comm=C); Ap.setNullSpace(null); A = petsc.create_matrix(LEFT); K1, K2, K3, K4 = solver(A, "bcgs", "jacobi"), solver(Ap, "cg", "hypre"), solver(Mv, "cg", "jacobi"), solver(Mp, "cg", "jacobi"); vol = np.pi**3; curl = ufl.curl(un); EN, SW = fem.form(inner(un, un)/2*dx), fem.form(inner(curl, curl)/2*dx); total = lambda f: C.allreduce(fem.assemble_scalar(f), MPI.SUM)/vol; un.x.array[:] = u1.x.array; T, E, W = [0.], [total(EN)], [total(SW)]; n = round(END/dt); C.rank == 0 and print("unknowns", V.dofmap.index_map.size_global*3+Q.dofmap.index_map.size_global, "steps", n, flush=True)
def vec(f, k, x, bc=()):
    z = petsc.assemble_vector(f); z.ghostUpdate(PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)
    if bc: petsc.set_bc(z, bc)
    k.solve(z, x.x.petsc_vec); x.x.scatter_forward(); z.destroy(); assert k.getConvergedReason() > 0, k.getConvergedReason()
psi = fem.Function(Q)
for i in range(1, n+1):
    A.zeroEntries(); petsc.assemble_matrix(A, LEFT, bcs=bcs); A.assemble(); us.x.array[:] = 2*u1.x.array-u0.x.array; vec(RIGHT, K1, us, bcs); z = petsc.assemble_vector(DIV); z.ghostUpdate(PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE); null.remove(z); K2.solve(z, phi.x.petsc_vec); phi.x.scatter_forward(); z.destroy(); vec(PRE, K4, psi); un.x.array[:] = us.x.array; vec(FIX, K3, un, bcs); p.x.array[:] += phi.x.array-nu*psi.x.array; u0.x.array[:] = u1.x.array; u1.x.array[:] = un.x.array; T.append(i*dt); E.append(total(EN)); W.append(total(SW))
    if C.rank == 0 and i % 20 == 0: print(f"t {i*dt:.2f} energy {E[-1]:.6f} swirl {W[-1]:.5f} its {K1.getIterationNumber()} {K2.getIterationNumber()} {time.time()-t0:.0f} s", flush=True)
if C.rank == 0: judge(T, E, W, N**3, time.time()-t0, unknowns=V.dofmap.index_map.size_global*3+Q.dofmap.index_map.size_global)
