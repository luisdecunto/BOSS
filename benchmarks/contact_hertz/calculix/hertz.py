"""CalculiX: Hertz and Cattaneo-Mindlin line contact, small strain. python hertz.py MESH
Contact with stiff springs (surface to surface). STIFF and HOLD (surroundings): their stiffness against overlap and against slip. TYPE=MORTAR would use multipliers, but it does not accept flat cells."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from hertz_exact import *
msh, how = sys.argv[1], os.environ.get("TYPE", "SURFACE TO SURFACE"); X, G = read_gmsh(msh+".msh"); A, B = G["CYL"][1][:, ORDER[9]], G["SLAB"][1][:, ORDER[9]]; ids = lambda g: sorted(set(G[g][1].ravel())); stiff = float(os.environ.get("STIFF", 3e3)); hold = float(os.environ.get("HOLD", stiff))
arc = [e for e in G["ARC"][1] if np.abs(X[e-1, 0]).max() < .3 and X[e-1, 1].max() < .1]; low = [e for e in G["SURF"][1] if np.abs(X[e-1, 0]).max() < .4]          # only this part can touch
up, down = side_of(A, arc), side_of(B, low); spring = how != "MORTAR"
t = nodes(X)+elements("CPE6", "CYL", A)+elements("CPE6", "SLAB", B, len(A)+1)+nset("TOP", ids("TOP"))+nset("BOT", ids("BOT"))+"*SURFACE, NAME=ARC\n"+"".join(f"{e+1}, S{s}\n" for e, s in up)+"*SURFACE, NAME=LOW\n"+"".join(f"{e+1+len(A)}, S{s}\n" for e, s in down)
t += f"""*MATERIAL, NAME=M
*ELASTIC
{E}, {NU}
*SOLID SECTION, ELSET=CYL, MATERIAL=M
*SOLID SECTION, ELSET=SLAB, MATERIAL=M
*SURFACE INTERACTION, NAME=TOUCH
*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE={'LINEAR' if spring else 'HARD'}
{str(stiff) if spring else ''}
*FRICTION
1e-9, {hold}
*CONTACT PAIR, INTERACTION=TOUCH, TYPE={how}
ARC, LOW
*BOUNDARY
BOT, 1, 2
""".replace("=HARD\n\n", "=HARD\n")
out = "*NODE FILE, FREQUENCY=1000, OUTPUT=2D\nU, RF\n*CONTACT FILE, FREQUENCY=1000\nCDIS, CSTR\n*END STEP\n"; moves = [(0., -PRESS*(k+1)/NP) for k in range(NP)]+[(DRAG*(k+1)/ND, -PRESS) for k in range(ND)]
for k, (x, y) in enumerate(moves): t += "*STEP, INC=200\n"+(f"*CHANGE FRICTION, INTERACTION=TOUCH\n*FRICTION\n{MU}, {hold}\n" if k == NP else "")+f"*STATIC\n1., 1.\n*BOUNDARY\nTOP, 1, 1, {x:.12g}\nTOP, 2, 2, {y:.12g}\n"+out
ok = run("hertz", t)
U, F, C = fields("hertz", "DISP"), fields("hertz", "FORC"), fields("hertz", "CONTACT"); top = set(ids("TOP")); steps = []; mids = [tuple(e) for e in arc]; assert ok and len(C) == NP+ND, (ok, len(C))
for (_, kf, f), (_, kc, c) in zip(F, C):
    w = np.array([q in top for q in kf]); Q, P = float(f[w, 0].sum()), float(-f[w, 1].sum()); v = {q: (max(0., a[3]), a[4]) for q, a in zip(kc, c)}; g = lambda q: np.array(v.get(q, (0., 0.)))
    m = np.array([(g(a)+g(b)+4*g(d))/6 for a, b, d in mids]); steps.append((P, Q, np.array([X[d-1, 0] for _, _, d in mids]), m[:, 0], m[:, 1])); print("P %.4e Q %.4e Q/muP %.3f peak %.4f exact %.4f" % (P, Q, Q/P/MU, m[:, 0].max(), 2*P/np.pi/half_width(P)), flush=True)
save(f"hertz_{msh}", contact=how, dofs=2*len(X), **compare(steps))
