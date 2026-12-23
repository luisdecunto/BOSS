"""GetFEM: slow flow through a square array of cylinders. Own mesh of curved quadratic cells between the cylinder and the square, velocity quadratic, pressure linear and discontinuous. python pores_gf.py CELLS_AROUND CELLS_ACROSS"""
import json, sys, time
import getfem as gf, numpy as np
gf.util("trace level", 0); gf.util("warning level", 0); na, nr = int(sys.argv[1]), int(sys.argv[2]); REF = {.1: 24.83, .2: 51.53, .3: 102.90, .4: 217.89, .5: 532.55, .6: 1763., .7: 13520.}; rows = []
def grid(a):
    m = gf.Mesh("empty", 2); T = np.linspace(0, 2*np.pi, 2*na+1)[:-1]+np.pi/4; c = np.stack([np.cos(T), np.sin(T)]); q = .5*c/np.abs(c).max(0); S = np.linspace(0, 1, 2*nr+1)                # circle and square at the same angle
    P = lambda i, j: .5+a*c[:, i % (2*na)]*(1-S[j])+q[:, i % (2*na)]*S[j]; gt = gf.GeoTrans("GT_QK(2,2)")
    for i in range(0, 2*na, 2):
        for j in range(0, 2*nr, 2): m.add_convex(gt, np.array([P(i+k, j+l) for l in (0, 1, 2) for k in (2, 1, 0)]).T[:, :, None])
    return m
for c, ref in REF.items():
    a = np.sqrt(c/np.pi); t0 = time.time(); m = grid(a); f = m.outer_faces(); N = np.array([m.normal_of_face(int(k), int(q)) for k, q in f.T]).T; mid = np.array([m.pts(np.unique(m.pid_in_faces(np.array([[k], [q]])))).mean(1) for k, q in f.T]).T; box = np.abs(mid-.5).max(0) > .4999; [m.set_region(r, f[:, s]) for r, s in ((1, ~box), (2, box & (mid[0] < 1e-3)), (3, box & (mid[0] > .999)), (4, box & (np.abs(mid[1]-.5) > .4999)))]
    mu, mp = gf.MeshFem(m, 2), gf.MeshFem(m, 1); mu.set_classical_fem(2); mp.set_fem(gf.Fem("FEM_QK_DISCONTINUOUS(2,1)")); mi = gf.MeshIm(m, 7); md = gf.Model("real"); md.add_fem_variable("u", mu); md.add_fem_variable("p", mp); md.add_linear_term(mi, "Grad_u:Grad_Test_u-p*Div_Test_u-Test_p*Div_u"); md.add_linear_term(mi, "-Test_u(1)", 2)          # pressure 1 on the left, 0 on the right
    md.add_Dirichlet_condition_with_simplification("u", 1); X = mu.basic_dof_nodes(); side = np.unique(np.concatenate([mu.basic_dof_on_region(r) for r in (2, 3, 4)])); side = side[side % 2 == 1]; B = gf.Spmat("empty", len(side), mu.nbdof()); [B.add(k, int(d), 1.) for k, d in enumerate(side)]; md.add_variable("ls", len(side)); md.add_constraint_with_multipliers("u", "ls", B, np.zeros(len(side)))
    assert md.solve("max_res", 1e-8, "max_iter", 3)[1], "GetFEM found no solution"; U = float(np.ravel(gf.asm("generic", mi, 0, "u(1)", -1, md))[0]); rows.append(dict(solid=c, drag=1/U, ref=ref, err=1/U/ref-1, area=float(np.ravel(gf.asm("generic", mi, 0, "1", -1, md))[0]+c), unknowns=int(mu.nbdof()+mp.nbdof()), wall=time.time()-t0)); print("RESULT", rows[-1], flush=True)
json.dump(rows, open("pores.json", "w"))
