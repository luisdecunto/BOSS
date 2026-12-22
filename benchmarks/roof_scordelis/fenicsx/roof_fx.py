"""FEniCSx has no shell elements, but it takes any weak form: a shell with shear (Naghdi: movement and rotation of the wall) written on the known shape of the roof. python roof_fx.py DEGREE CELLS ..."""
import json, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
E, nu, h, R, L, Q = 4.32e8, 0., .25, 25., 50., 90.
def roof(k, n):
    m = mesh.create_rectangle(MPI.COMM_WORLD, [[0, 0], [np.radians(40), L/2]], [n, n], mesh.CellType.quadrilateral); el = basix.ufl.element("Lagrange", "quadrilateral", k, shape=(5,)); V = fem.functionspace(m, el); w, z = ufl.TrialFunction(V), ufl.TestFunction(V); a = ufl.SpatialCoordinate(m)[0]
    A = ufl.as_vector([ufl.cos(a), 0, -ufl.sin(a)]); B = ufl.as_vector([0, 1, 0]); Nn = ufl.as_vector([ufl.sin(a), 0, ufl.cos(a)])           # along the arc, along the roof, outwards
    d1, d2 = lambda f: f.dx(0)/R, lambda f: f.dx(1); dA, dN = -Nn/R, A/R                                                                  # derivatives of A and Nn along the arc
    def strains(w):
        u = ufl.as_vector([w[0], w[1], w[2]]); b1, b2 = w[3], w[4]; r = b1*A+b2*B; dr1 = d1(b1)*A+b1*dA+d1(b2)*B; dr2 = d2(b1)*A+d2(b2)*B; u1, u2 = d1(u), d2(u)
        return ufl.as_vector([ufl.dot(u1, A), ufl.dot(u2, B), ufl.dot(u1, B)+ufl.dot(u2, A)]), ufl.as_vector([ufl.dot(dr1, A)+ufl.dot(u1, dN), ufl.dot(dr2, B), ufl.dot(dr1, B)+ufl.dot(dr2, A)+ufl.dot(u2, dN)]), ufl.as_vector([ufl.dot(u1, Nn)+b1, ufl.dot(u2, Nn)+b2])
    C = E/(1-nu**2)*ufl.as_matrix([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]]); G = E/2/(1+nu); (e, c, g), (e_, c_, g_) = strains(w), strains(z); form = R*(h*ufl.dot(C*e, e_)+h**3/12*ufl.dot(C*c, c_)+5/6*G*h*ufl.dot(g, g_))*ufl.dx
    at = lambda i, k_, s: fem.dirichletbc(np.float64(0), fem.locate_dofs_geometrical((V.sub(i), V.sub(i).collapse()[0]), lambda x: np.isclose(x[k_], s))[0], V.sub(i)); bcs = [at(0, 1, 0.), at(2, 1, 0.), at(1, 1, L/2), at(4, 1, L/2), at(0, 0, 0.), at(3, 0, 0.)]          # wall at one end, two planes of symmetry
    t0 = time.time(); s = LinearProblem(form, -Q*R*z[2]*ufl.dx, bcs=bcs, petsc_options_prefix="roof", petsc_options=dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")).solve(); X = V.tabulate_dof_coordinates(); i = int(np.argmin(np.hypot(X[:, 0]-np.radians(40), X[:, 1]-L/2))); return -float(s.x.array[5*i+2]), len(s.x.array), time.time()-t0
k = int(sys.argv[1]); res = []
for n in map(int, sys.argv[2:]): w, N, t = roof(k, n); res.append(dict(cells=n, sag=w, unknowns=N, wall=t)); print("RESULT", k, res[-1])
json.dump(dict(degree=k, runs=res, sag=res[-1]["sag"]), open(f"roof_{k}.json", "w"))
