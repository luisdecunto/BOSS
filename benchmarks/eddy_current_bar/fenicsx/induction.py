"""FEniCSx, induction heating (axisymmetric): alternating current in a coil -> magnetic field -> eddy currents in a steel bar -> heat -> temperature.
check: endless bar in a uniform alternating field, power against the exact Bessel solution. coil: a real coil around a short bar, 20 s of heating with losses."""
import json, sys, time
import gmsh, numpy as np, ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gio
from mpi4py import MPI
from scipy.special import iv
mode, h = sys.argv[1], float(sys.argv[2]); t0 = time.time(); mu0, sig, R, f = 4e-7*np.pi, 4e6, .02, 5000.; w = 2*np.pi*f; dl = np.sqrt(2/(w*mu0*sig)); H = .005 if mode == "check" else .04; turns = [] if mode == "check" else [(.027, z) for z in np.linspace(-.03, .03, 6)]; rc = .0032; Hs = 1e5
gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ; bar = o.addRectangle(0, -H, 0, R, 2*H); parts = [(2, bar)]
if turns: air = o.addRectangle(0, -.2, 0, .2, .4); coils = [(2, o.addDisk(a, z, 0, rc, rc)) for a, z in turns]; _, pm = o.fragment([(2, air)], parts+coils); o.synchronize(); B_ = [t for _, t in pm[1]]; C_ = [t for q in pm[2:] for _, t in q]; A_ = [t for _, t in gmsh.model.getEntities(2) if t not in B_+C_]; [gmsh.model.addPhysicalGroup(2, g, k) for g, k in ((B_, 1), (A_, 2), (C_, 3))]
else: o.synchronize(); gmsh.model.addPhysicalGroup(2, [bar], 1)
F = gmsh.model.mesh.field; edge = lambda tags: sorted({abs(c) for _, c in gmsh.model.getBoundary([(2, t) for t in tags], oriented=False)})
bb = lambda c: gmsh.model.getBoundingBox(1, c); skinc = [c for c in edge(B_ if turns else [bar]) if bb(c)[3] > .01 and (turns or bb(c)[0] > .01)]; F.add("Distance", 1); F.setNumbers(1, "CurvesList", skinc); F.setNumber(1, "Sampling", 400); expr = f"{h}*{dl}+0.25*F1"
if turns: F.add("Distance", 2); F.setNumbers(2, "CurvesList", edge(C_)); F.setNumber(2, "Sampling", 60); expr = f"Min({expr},0.0008+0.25*F2)"
F.add("MathEval", 3); F.setString(3, "F", expr); F.setAsBackgroundMesh(3); [gmsh.option.setNumber("Mesh."+k, 0) for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature")]; gmsh.option.setNumber("Mesh.MeshSizeMax", .012); gmsh.option.setNumber("Mesh.MeshSizeMin", .5*h*dl); gmsh.model.mesh.generate(2); D = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2); gmsh.finalize(); m, ct = D.mesh, D.cell_tags; dx = ufl.Measure("dx", m, subdomain_data=ct, metadata=dict(quadrature_degree=6)); ds = ufl.Measure("ds", m); x = ufl.SpatialCoordinate(m); r = x[0]
import basix.ufl as bu
W = fem.functionspace(m, bu.element("Lagrange", m.basix_cell(), 2, shape=(2,))); (a, b), (p, q) = ufl.TrialFunctions(W) if False else ufl.split(ufl.TrialFunction(W)), ufl.split(ufl.TestFunction(W)); c = lambda g: ufl.as_vector((-g.dx(1), g.dx(0)+g/r)); I0 = 1e3; J0 = I0/(np.pi*rc**2)
K = lambda g, s: ufl.inner(c(g), c(s))/mu0*r; form = (K(a, p)+K(b, q))*dx+w*sig*(-b*p+a*q)*r*dx(1); Z = fem.Constant(m, 0.); rhs = (J0*p*r*dx(3) if turns else Hs*R*p*ufl.conditional(ufl.gt(x[0], R*(1-1e-6)), 1., 0.)*ds(metadata=dict(quadrature_degree=6)))+Z*q*dx
out = (lambda y: np.isclose(y[0], 0)) if mode == "check" else (lambda y: np.isclose(y[0], 0) | np.isclose(y[0], .2) | np.isclose(np.abs(y[1]), .2)); bc = fem.dirichletbc(np.zeros(2), fem.locate_dofs_geometrical(W, out), W); lu = dict(ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps"); S = LinearProblem(form, rhs, bcs=[bc], petsc_options=lu, petsc_options_prefix="em_").solve(); S = S[0] if isinstance(S, tuple) else S
E2 = (S[0]**2+S[1]**2)*w**2; qv = .5*sig*E2; P = fem.assemble_scalar(fem.form(2*np.pi*qv*r*dx(1))); I = lambda e, d=dx: fem.assemble_scalar(fem.form(e*d)); res = dict(mode=mode, dofs=W.dofmap.index_map.size_global*2, skin_depth_mm=dl*1e3, power_W=P)
if mode == "check": k = (1+1j)/dl; ex = 2*np.pi*R*.5*Hs**2*(k*iv(1, k*R)/(sig*iv(0, k*R))).real*2*H; res.update(power_exact_W=ex, error=P/ex-1)
else:                                               # power also from the source side: energy given by the coil must equal the heat in the bar
    src = I(-w*.5*J0*S[1]*2*np.pi*r, dx(3)); res.update(power_from_coil_W=abs(src), mismatch=abs(src)/P-1)
    from dolfinx.mesh import create_submesh
    sm, cm = create_submesh(m, 2, ct.find(1))[:2]; V = fem.functionspace(sm, ("Lagrange", 2)); Q = fem.functionspace(sm, ("DG", 1)); Wb = fem.functionspace(sm, bu.element("Lagrange", sm.basix_cell(), 2, shape=(2,))); Sb = fem.Function(Wb); cells = np.arange(sm.topology.index_map(2).size_local); em = cm.sub_topology_to_topology(cells, False) if hasattr(cm, "sub_topology_to_topology") else np.asarray(cm)[cells]; Sb.interpolate(S, cells0=np.asarray(em), cells1=cells)
    y = ufl.SpatialCoordinate(sm); rr = y[0]; Tn, T0_ = fem.Function(V), fem.Function(V); T0_.x.array[:] = 20.; Tn.x.array[:] = 20.; s = ufl.TestFunction(V); u = ufl.TrialFunction(V); rc_, kt, hc, dt = 7800*600., 30., 20., .25; scale = (4000./P)**.5; dX = ufl.Measure("dx", sm, metadata=dict(quadrature_degree=6)); dS = ufl.Measure("ds", sm); skin = ufl.conditional(ufl.gt(rr, 1e-9), 1., 0.); eps = 5.67e-8*.8; lam = lambda T, T0: hc*(T-20)+eps*((T0+273.15)**3*(T+273.15)-293.15**4); qh = scale**2*.5*sig*w**2*(Sb[0]**2+Sb[1]**2); aT = rc_/dt*u*s*rr*dX+kt*ufl.inner(ufl.grad(u), ufl.grad(s))*rr*dX
    full = aT-rc_/dt*T0_*s*rr*dX-qh*s*rr*dX+lam(u, T0_)*s*rr*dS; lp = LinearProblem(ufl.lhs(full), ufl.rhs(full), u=Tn, bcs=[], petsc_options=lu, petsc_options_prefix="th_"); A = lambda e, d=dX: fem.assemble_scalar(fem.form(2*np.pi*e*rr*d)); Pb = A(qh); store, lost, rows, fr = A(rc_*Tn), 0., [], []; e0 = store
    for i in range(80):
        old = T0_.x.array.copy(); lp.solve(); lost += dt*A(lam(Tn, T0_), dS); T0_.x.array[:] = Tn.x.array; rows.append([(i+1)*dt, float(Tn.x.array.max()), float(Tn.x.array.min()), lost]); fr.append(Tn.x.array.copy())
    st = A(rc_*Tn)-e0; res.update(coil_current_A=I0*scale, heat_in_J=Pb*20, stored_J=st, lost_J=lost, balance=(st+lost)/(Pb*20), T_max=rows[-1][1], T_min=rows[-1][2], rows=rows); Vv = fem.functionspace(m, ("Lagrange", 2)); fl = fem.Function(Vv); fl.x.array[:] = S.x.array[0::2]*Vv.tabulate_dof_coordinates()[:, 0]*scale; np.savez_compressed("fields_coil.npz", x=V.tabulate_dof_coordinates(), t=V.dofmap.list, T=np.array(fr), xa=Vv.tabulate_dof_coordinates(), ta=Vv.dofmap.list, flux=fl.x.array, turns=np.array(turns), rc=rc)
res["wall"] = time.time()-t0; json.dump(res, open(f"induction_{mode}_{h}.json", "w"), indent=1, default=float); print("RESULT", {k: v for k, v in res.items() if k != "rows"})
