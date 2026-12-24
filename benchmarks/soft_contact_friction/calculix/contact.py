"""CalculiX: the same benchmark as in getfem/contact.py (mesh, law, pressing, dragging, friction from the start). python contact.py MESH POISSON TAG [DRAG]
Law: C10 (I1-3) + 1/D1 (J-1)^2 with C10 = G/2, D1 = 2/K. Contact with stiff springs (STIFF: against overlap, HOLD: against slip).
DRAG_STEP must be small: with .025 even a slide without friction needs a sideways force of 1.4 % of the pressing force. This error halves with the step."""
import os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
msh, nu, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]; drag = float(sys.argv[4]) if len(sys.argv) > 4 else 1.; E, press, fr = 1., .3, .3; G_, K = E/2/(1+nu), E/3/(1-2*nu); stiff, hold = float(os.environ.get("STIFF", 100)), float(os.environ.get("HOLD", 100)); cell = os.environ.get("CELL", "CPE6")
t0 = time.time(); X, G = read_gmsh(msh+".msh"); A, B = G["CYL"][1][:, ORDER[9]], G["SLAB"][1][:, ORDER[9]]; ids = lambda g: sorted(set(G[g][1].ravel())); up, down = side_of(A, G["ARC"][1]), side_of(B, G["SURF"][1]); NP, ND = 15, max(1, round(drag/float(os.environ.get("DRAG_STEP", .003125))))
t = nodes(X)+elements(cell, "CYL", A)+elements(cell, "SLAB", B, len(A)+1)+nset("TOP", ids("TOP"))+nset("BOT", ids("BOT"))+"*SURFACE, NAME=ARC\n"+"".join(f"{e+1}, S{s}\n" for e, s in up)+"*SURFACE, NAME=LOW\n"+"".join(f"{e+1+len(A)}, S{s}\n" for e, s in down)
t += f"*MATERIAL, NAME=SOFT\n*HYPERELASTIC, NEO HOOKE\n{G_/2:.10g}, {2/K:.10g}\n*SOLID SECTION, ELSET=CYL, MATERIAL=SOFT\n*SOLID SECTION, ELSET=SLAB, MATERIAL=SOFT\n*SURFACE INTERACTION, NAME=TOUCH\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{stiff}\n*FRICTION\n{fr}, {hold}\n*CONTACT PAIR, INTERACTION=TOUCH, TYPE=SURFACE TO SURFACE\nARC, LOW\n*BOUNDARY\nBOT, 1, 2\n"
def step(n, x, y): return f"*STEP, NLGEOM, INC=2000\n*STATIC\n{1/n:.10g}, 1., 1e-7, {1/n:.10g}\n*BOUNDARY\nTOP, 1, 1, {x}\nTOP, 2, 2, {y}\n*NODE FILE, OUTPUT=2D\nU, RF\n*END STEP\n"
ok = run(tag, t+step(NP, 0., -press)+step(ND, drag, -press)); rows = []; top = ids("TOP")
for s, k, f in fields(tag, "FORC"): w = np.isin(k, top); rows.append(["press" if s <= 1+1e-9 else "drag", press*min(s, 1), drag*max(s-1, 0), float(-f[w, 1].sum()), float(f[w, 0].sum())])
for r in rows[::max(1, len(rows)//12)]+rows[-1:]: print("ROW %s press %.3f drag %.3f N %.5f T %.5f T/N %.4f" % (*r, r[4]/r[3] if r[3] else 0))
save("calculix_"+tag, status="completed" if ok else "stopped", wall=time.time()-t0, unknowns=2*len(X), rows=rows)
