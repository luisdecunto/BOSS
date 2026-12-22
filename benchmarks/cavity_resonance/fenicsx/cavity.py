"""FEniCSx, 3D electromagnetics: resonances of a closed metal box (1.0 x 0.8 x 0.6), edge elements. Exact: pi^2 (l^2/a^2 + m^2/b^2 + n^2/c^2)."""
import json, sys, time
import numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from slepc4py import SLEPc
n, deg = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); L = (1., .8, .6); m = mesh.create_box(MPI.COMM_WORLD, [np.zeros(3), np.array(L)], [n, max(1, round(.8*n)), max(1, round(.6*n))]); V = fem.functionspace(m, ("N1curl", deg)); u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
m.topology.create_connectivity(2, 3); z = fem.Function(V); bc = fem.dirichletbc(z, fem.locate_dofs_topological(V, 2, mesh.exterior_facet_indices(m.topology))); A = assemble_matrix(fem.form(ufl.inner(ufl.curl(u), ufl.curl(v))*ufl.dx), [bc], diag=1.); A.assemble(); B = assemble_matrix(fem.form(ufl.inner(u, v)*ufl.dx), [bc], diag=0.); B.assemble()
ex = np.sort([np.pi**2*((i/L[0])**2+(j/L[1])**2+(k/L[2])**2) for i in range(5) for j in range(5) for k in range(5) if (i > 0)+(j > 0)+(k > 0) >= 2 for _ in range(2 if i*j*k else 1)])[:8]
E = SLEPc.EPS().create(MPI.COMM_WORLD); E.setOperators(A, B); E.setProblemType(SLEPc.EPS.ProblemType.GHEP); E.setDimensions(12); E.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE); E.setTarget(1.1*ex[2]); E.setTolerances(1e-8, 200); st = E.getST(); st.setType("sinvert"); k = st.getKSP(); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); E.solve()
ev = np.sort([E.getEigenvalue(i).real for i in range(E.getConverged())]); low = ev[(ev > .3*ex[0]) & (np.abs(ev-1) > 1e-6)][:8]; r = dict(dofs=V.dofmap.index_map.size_global, degree=deg, eigenvalues=low.tolist(), exact=ex.tolist(), max_error=float(np.abs(low/ex[:len(low)]-1).max()), found=len(low), wall=time.time()-t0); json.dump(r, open(f"cavity_{n}_{deg}.json", "w"), indent=1); 
from dolfinx import geometry                              # size of the field on a grid, for the picture
G = np.stack(np.meshgrid(*[(np.arange(k)+.5)/k*l for k, l in zip((40, 32, 24), L)], indexing="ij"), -1).reshape(-1, 3); T = geometry.bb_tree(m, 3); C = geometry.compute_colliding_cells(m, geometry.compute_collisions_points(T, G), G); cl = np.array([C.links(i)[0] for i in range(len(G))]); Ef, F = fem.Function(V), []
for lam in low[:6]:
    i = min((i for i in range(E.getConverged()) if i not in [f[0] for f in F]), key=lambda i: abs(E.getEigenvalue(i).real-lam)); vec = A.createVecRight(); E.getEigenvector(i, vec); Ef.x.array[:] = vec.array; F.append((i, np.linalg.norm(Ef.eval(G, cl), axis=1).reshape(40, 32, 24)))
np.savez_compressed("fields_cavity.npz", E=np.array([f[1] for f in F], "f4"), k2=low[:6]); print("RESULT cavity", {k: v for k, v in r.items() if k not in ("eigenvalues", "exact")}, np.round(low, 3), np.round(ex, 3))
