"""FEniCSx (built for real numbers): real and imaginary part as two unknowns. python sound_fx.py WAVENUMBER CELL_SIZE ..."""
import json, sys, time
import basix.ufl, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from sound import *
k = float(sys.argv[1]); runs = []
for h in map(float, sys.argv[2:]):
    t0 = time.time(); g = mesh(h); D = gio.model_to_mesh(g.model, MPI.COMM_WORLD, 0, gdim=2); g.finalize(); m = D.mesh; V = fem.functionspace(m, basix.ufl.element("Lagrange", "triangle", 3, shape=(2,))); u, v = ufl.TrialFunction(V), ufl.TestFunction(V); x = ufl.SpatialCoordinate(m); r = ufl.sqrt(ufl.dot(x, x)); er = x/r; et = ufl.as_vector([-er[1], er[0]]); dx = ufl.dx(subdomain_data=D.cell_tags); ds = ufl.ds(subdomain_data=D.facet_tags)
    s, S = 1/(ROUT*1.0001-r), ufl.ln((ROUT*1.0001-RIN)/(ROUT*1.0001-r)); a, b = s/k, S/(k*r)          # stretching: gamma = 1 + i a along the radius, 1 + i b around
    q = lambda p, d: (p[0]*d[0]-p[1]*d[1], p[0]*d[1]+p[1]*d[0]); dv = lambda p, d: ((p[0]*d[0]+p[1]*d[1])/(d[0]**2+d[1]**2), (p[1]*d[0]-p[0]*d[1])/(d[0]**2+d[1]**2)); ga, gb = (1, a), (1, b); cr, ct, cm = dv(gb, ga), dv(ga, gb), q(ga, gb)
    G = lambda w, e: ufl.dot(ufl.grad(w), e); part = lambda c, f: (c[0]*f(u[0])-c[1]*f(u[1]), c[0]*f(u[1])+c[1]*f(u[0]))          # (complex number) times (complex field)
    form = sum((ufl.dot(ufl.grad(u[i]), ufl.grad(v[i]))-k*k*u[i]*v[i])*dx(1) for i in (0, 1))+sum((part(cr, lambda w: G(w, er))[i]*G(v[i], er)+part(ct, lambda w: G(w, et))[i]*G(v[i], et)-k*k*part(cm, lambda w: w)[i]*v[i])*dx(2) for i in (0, 1))
    n = er; L = (-k*n[0]*ufl.sin(k*x[0])*v[0]+k*n[0]*ufl.cos(k*x[0])*v[1])*ds(11)          # the wall does not move: scattered slope cancels the incoming one
    U = LinearProblem(form, L, petsc_options_prefix="s", bcs=[], petsc_options=dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")).solve(); X = V.tabulate_dof_coordinates(); w = U.x.array[0::2]+1j*U.x.array[1::2]; runs.append(dict(h=h, unknowns=2*len(X), wall=time.time()-t0, **judge(k, X[:, 0], X[:, 1], w))); print("RESULT", runs[-1])
np.savez_compressed("fields_sound.npz", x=X[:, 0], y=X[:, 1], u=w, k=k); json.dump(runs, open("sound.json", "w"))
