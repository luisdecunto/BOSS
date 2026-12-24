"""FEniCSx: quadratic triangles with linear pressure, contact by stiff springs. python crease_fx.py"""
import basix.ufl, ufl
from dolfinx import fem, mesh as dm
from dolfinx.fem import petsc
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from petsc4py import PETSc
from crease import *
g = mesh("block"); m = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2).mesh; g.finalize(); V = fem.functionspace(m, basix.ufl.mixed_element([basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)), basix.ufl.element("Lagrange", "triangle", 1)])); z, t, dz = fem.Function(V), ufl.TestFunction(V), ufl.TrialFunction(V); u, p = ufl.split(z); x = ufl.SpatialCoordinate(m)
top = dm.locate_entities_boundary(m, 1, lambda q: np.isclose(q[1], 0)); tag = dm.meshtags(m, 1, np.sort(top), np.full(len(top), 1, "i4")); ds = ufl.Measure("ds", m, subdomain_data=tag, metadata=dict(quadrature_degree=8)); F = ufl.Identity(2)+ufl.grad(u); J = ufl.det(F); gap = x[0]+u[0]; SHAPE = .5*(ufl.inner(F, F)-2)*ufl.dx(metadata=dict(quadrature_degree=4)); E = SHAPE-p*(J-1)*ufl.dx(metadata=dict(quadrature_degree=4))+.5*STIFF*ufl.max_value(-gap, 0)**2*ds(1); R = ufl.derivative(E, z, t); Rf, Jf = fem.form(R), fem.form(ufl.derivative(R, z, dz))
def dofs(i, where): S = V.sub(0).sub(i); Q, to = S.collapse(); d = fem.locate_dofs_geometrical((S, Q), where); return np.asarray(d[0]), Q.tabulate_dof_coordinates()[np.asarray(d[1])]
left, right, low, tip = dofs(0, lambda q: np.isclose(q[0], 0))[0], dofs(0, lambda q: np.isclose(q[0], W))[0], dofs(1, lambda q: np.isclose(q[1], -H))[0], dofs(0, lambda q: np.isclose(q[1], 0) & (q[0] > 1e-9) & (q[0] < FOLD+1e-9)); A = petsc.create_matrix(Jf); k = PETSc.KSP().create(); k.setOperators(A); k.setType("preonly"); k.getPC().setType("lu"); k.getPC().setFactorSolverType("mumps"); z.x.array[V.sub(1).collapse()[1]] = 1.
SX, SY, SP = V.sub(0).sub(0).collapse(), V.sub(0).sub(1).collapse(), np.asarray(V.sub(1).collapse()[1]).ravel(); NOW = [0.]
def guess(e):                                                # start each step with the even part of the compression added
    a = NOW[0]; z.x.array[np.asarray(SX[1]).ravel()] -= (e-a)*SX[0].tabulate_dof_coordinates()[:, 0]; z.x.array[np.asarray(SY[1]).ravel()] += (rise(e)-rise(a))*(SY[0].tabulate_dof_coordinates()[:, 1]/H+1); z.x.array[SP] += 1/(1-e)**2-1/(1-a)**2
def newton(e, d):
    old = z.x.array.copy(); guess(e); c = np.r_[left, right, low, tip[0]]; v = np.r_[0*left, 0*right-e*W, 0*low, -tip[1][:, 0]*(d+(1-d)*e)]; first = True
    for i in range(25):
        b = petsc.assemble_vector(Rf); r = b.array.copy(); r[c] = z.x.array[c]-v; n = np.abs(r).max(); b.destroy()
        if not np.isfinite(n) or n > 1e4: break
        if n < 1e-8: NOW[0] = e; return True
        A.zeroEntries(); petsc.assemble_matrix(A, Jf); A.assemble(); A.zeroRows(c.astype("i4"), 1.); q, s = A.createVecRight(), A.createVecRight(); q.array[:] = -r; k.solve(q, s); z.x.array[:] += s.array; q.destroy(); s.destroy()
    z.x.array[:] = old; return False
energy_ = fem.form(SHAPE)
def energy(): return float(fem.assemble_scalar(energy_))
print("unknowns", len(z.x.array), flush=True)
SHOTS = []
if os.environ.get("FIELDS"): AX = SX[0].tabulate_dof_coordinates()[:, :2]; ix, iy = np.asarray(SX[1]).ravel(), np.asarray(SY[1]).ravel(); D = fem.functionspace(m, ("DG", 1)); size = fem.Expression(ufl.sqrt(ufl.inner(F, F)-2), D.element.interpolation_points)
def shot(e, d):                                              # shape and size of the strain, for the video
    f = fem.Function(D); f.interpolate(size); SHOTS.append((e, d, (energy()-even(e))/FOLD**2, np.c_[AX[:, 0]+z.x.array[ix], AX[:, 1]+z.x.array[iy]], f.x.array.copy()))
if __name__ == "__main__":
    out = drive(newton, energy, shot if os.environ.get("FIELDS") else None); json.dump(dict(out, unknowns=len(z.x.array)), open("crease.json", "w"))
    if SHOTS: np.savez_compressed("fields.npz", state=np.array([q[:3] for q in SHOTS]), T=SX[0].dofmap.list[:, :3], P=np.array([q[3] for q in SHOTS]).astype("f4"), size=np.array([q[4] for q in SHOTS]).astype("f2"), cells=D.dofmap.list.astype("i4"))
