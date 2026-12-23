"""Right half (1 < x < 2) in GetFEM: takes the heat flux through the interface, returns its temperature. This is the link we have to write ourselves."""
import json, sys
import getfem as gf, numpy as np, precice
n = int(sys.argv[1]); m = gf.Mesh("regular simplices", np.linspace(1, 2, n+1), np.linspace(0, 1, n+1)); F = m.outer_faces(); N = np.array([m.normal_of_face(int(c), int(f)) for c, f in F.T]); m.set_region(1, F[:, N[:, 0] < -.9]); m.set_region(2, F[:, N[:, 0] > -.9]); mf, mi = gf.MeshFem(m, 1), gf.MeshIm(m, 4); mf.set_classical_fem(2); X = mf.basic_dof_nodes(); ue = lambda t: 1+X[0]**2+3*X[1]**2+1.2*t; I = np.where(np.abs(X[0]-1) < 1e-9)[0]; I = I[np.argsort(X[1, I])]
p = precice.Participant("GetFEM", "precice-config.xml", 0, 1); ids = p.set_mesh_vertices("Right-Mesh", X[:, I].T.copy())
if p.requires_initial_data(): p.write_data("Right-Mesh", "Temperature", ids, ue(0)[I])
p.initialize(); dt = p.get_max_time_step_size(); md = gf.Model("real"); md.add_fem_variable("u", mf); md.add_initialized_fem_data("un", mf, ue(0)); md.add_initialized_fem_data("b", mf, ue(0)); md.add_initialized_fem_data("q", mf, 0*ue(0)); md.add_initialized_data("dt", dt); md.add_initialized_data("f", 1.2-2-6)
md.add_linear_term(mi, "(u-un)/dt*Test_u+Grad_u.Grad_Test_u-f*Test_u"); md.add_linear_term(mi, "q*Test_u", 1); md.add_Dirichlet_condition_with_simplification("u", 2, "b"); t, err = 0., 0.
while p.is_coupling_ongoing():
    if p.requires_writing_checkpoint(): save, ts = md.variable("un").copy(), t
    q = np.zeros(mf.nbdof()); q[I] = p.read_data("Right-Mesh", "Flux", ids, dt); md.set_variable("q", q); md.set_variable("b", ue(t+dt)); assert md.solve("max_res", 1e-11, "max_iter", 5)[1], "GetFEM found no solution"; u = md.variable("u").copy(); p.write_data("Right-Mesh", "Temperature", ids, u[I]); p.advance(dt)
    if p.requires_reading_checkpoint(): md.set_variable("un", save); t = ts
    else: md.set_variable("un", u); t += dt; err = max(err, np.abs(u-ue(t)).max())
p.finalize(); np.savez(f"fields_right_{sys.argv[2]}.npz", x=mf.basic_dof_nodes().T, u=u); print("RESULT GetFEM", dict(max_error=float(err))); json.dump(dict(max_error=float(err)), open(f"right_{sys.argv[2]}.json", "w"))
