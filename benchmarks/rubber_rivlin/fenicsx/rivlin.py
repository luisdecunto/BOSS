"""FEniCSx: blown-up shell and twisted cylinder of rubber, in 3D. python rivlin.py MESH ELEMENT ...      ELEMENT: Q2Q1 (displacement and pressure), Q2, Q1 (displacement only)"""
import json, os, sys, time
import basix.ufl, gmsh, numpy as np, ufl
from dolfinx import fem
from dolfinx.io import gmsh as gio
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from rubber import *
def read(f): gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); gmsh.open(f+".msh"); D = gio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=3); gmsh.finalize(); return D.mesh, D.facet_tags
def solve(name, el):
    m, ft = read(name); c = m.basix_cell(); mixed = el == "Q2Q1"; k = int(el[1]); Eu = basix.ufl.element("Lagrange", c, k, shape=(3,)); W = fem.functionspace(m, basix.ufl.mixed_element([Eu, basix.ufl.element("Lagrange", c, 1)]) if mixed else Eu); w, t = fem.Function(W), ufl.TestFunction(W); u, v = (ufl.split(w)[0], ufl.split(t)[0]) if mixed else (w, t); q = {2: 5, 1: 2}[k]; dx = ufl.dx(metadata=dict(quadrature_degree=q))
    F = ufl.variable(ufl.Identity(3)+ufl.grad(u)); J = ufl.det(F); C = F.T*F; I1 = J**(-2/3)*ufl.tr(C); I2 = J**(-4/3)*(ufl.tr(C)**2-ufl.tr(C*C))/2; psi = C1*(I1-3)+C2*(I2-3)
    if mixed: p, h = ufl.split(w)[1], ufl.split(t)[1]; P = ufl.diff(psi+p*(J-1), F); R = ufl.inner(P, ufl.grad(v))*dx+(J-1-p/K)*h*dx
    else: R = ufl.inner(ufl.diff(psi+K/2*(J-1)**2, F), ufl.grad(v))*dx
    sub = (W.sub(0), W.sub(0).collapse()[0]) if mixed else W; V = W.sub(0).collapse()[0] if mixed else W; g = fem.Function(V); d = lambda tag, s=None: fem.locate_dofs_topological(sub if s is None else ((W.sub(0).sub(s), V.sub(s).collapse()[0]) if mixed else (W.sub(s), W.sub(s).collapse()[0])), 2, ft.find(tag)); par = (lambda s: W.sub(0).sub(s)) if mixed else (lambda s: W.sub(s)); shell = "shell" in name
    main = fem.dirichletbc(g, d(11 if shell else 21), W.sub(0)) if mixed else fem.dirichletbc(g, d(11 if shell else 21)); bcs = [main]; zero = [fem.Function(V.sub(s).collapse()[0]) for s in range(3)]
    if shell: bcs = [fem.dirichletbc(zero[s], d(13+s, s), par(s)) for s in range(3)]+bcs
    else: bcs.append(fem.dirichletbc(g, d(22), W.sub(0)) if mixed else fem.dirichletbc(g, d(22)))
    prob = NonlinearProblem(R, w, bcs=bcs, petsc_options_prefix="r_", petsc_options=dict(snes_rtol=1e-9, snes_atol=1e-9, snes_max_it=30, snes_linesearch_type="basic", ksp_type="preonly", pc_type="lu", pc_factor_mat_solver_type="mumps")); X = V.tabulate_dof_coordinates(); form = fem.form(R); out, its, t0, U = [], 0, time.time(), []; back = np.asarray(W.sub(0).collapse()[1]) if mixed else np.arange(len(w.x.array)); steps = STEPS_SHELL if shell else STEPS_CYL
    def value(s, x): return (s-1)*x if shell else np.stack([np.cos(s*x[2])*x[0]-np.sin(s*x[2])*x[1]-x[0], np.sin(s*x[2])*x[0]+np.cos(s*x[2])*x[1]-x[1], 0*x[2]])
    done = 0.; s_ = 1. if shell else 0.
    for s in steps:
        g.interpolate(lambda x: value(s, x)); prob.solve(); n = prob.solver.getIterationNumber()
        if prob.solver.getConvergedReason() <= 0: break
        U.append(w.x.array[back].reshape(-1, 3).astype("f4")); its += n; f = fem.assemble_vector(form).array[back].reshape(-1, 3); y = X+w.x.array[back].reshape(-1, 3)
        if shell: i = np.linalg.norm(X, axis=1) < A+1e-6; out.append(float((f[i]*y[i]/np.linalg.norm(y[i], axis=1)[:, None]).sum()/(np.pi/2*s**2))); done = s
        else: i = X[:, 2] > 1-1e-7; out.append((float((y[i, 0]*f[i, 1]-y[i, 1]*f[i, 0]).sum()), float(f[i, 2].sum()))); done = s
    r = dict(element=el, unknowns=int(len(w.x.array)), newton=its, wall=time.time()-t0, steps=steps[:len(out)].tolist(), completed=len(out) == len(steps))
    if shell: ex = [shell_pressure(s) for s in steps[:len(out)]]; r.update(pressure=out, exact=ex, error=out[-1]/ex[-1]-1 if out else None)
    else: ex = [(torque(s), end_force(s)) for s in steps[:len(out)]]; r.update(torque=[o[0] for o in out], force=[o[1] for o in out], torque_error=out[-1][0]/ex[-1][0]-1 if out else None, force_error=out[-1][1]/ex[-1][1]-1 if out else None)
    if mixed: np.savez_compressed(f"fields_{name}.npz", X=X, u=U, steps=steps, cells=V.dofmap.list)
    print("RESULT", name, {a: b for a, b in r.items() if not isinstance(b, list)}, flush=True); return r
if __name__ == "__main__":
    pre = sys.argv[1]; json.dump({f"{k}_{e}": solve(f"{pre}_{k}", e) for e in sys.argv[2:] for k in ("shell", "cyl")}, open(f"rivlin_{pre}.json", "w"))
