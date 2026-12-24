"""CalculiX: blown-up shell and twisted cylinder of rubber, in 3D. python rivlin.py MESH KIND [ELEMENT]      ELEMENT: C3D20R (fewer integration points) or C3D20"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from rubber import *
pre, kind, el = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "C3D20R"; shell = kind == "shell"; X, G = read_gmsh(f"{pre}_{kind}.msh"); C = G["BODY"][1][:, ORDER[17]]; on = lambda g: sorted(set(G[g][1].ravel())); held = on("INNER") if shell else sorted(set(on("BOT")+on("TOP"))); steps = STEPS_SHELL if shell else STEPS_CYL
def move(p, s):                                              # where a held node has to be
    if shell: return p*(s-1)
    a = s*p[2]; return np.array([np.cos(a)*p[0]-np.sin(a)*p[1]-p[0], np.sin(a)*p[0]+np.cos(a)*p[1]-p[1], 0])
t = nodes(X)+elements(el, "BODY", C)+nset("HELD", held)+f"""*MATERIAL, NAME=RUBBER
*HYPERELASTIC, MOONEY-RIVLIN
{C1}, {C2}, {2/K}
*SOLID SECTION, ELSET=BODY, MATERIAL=RUBBER
"""
if shell: t += "*BOUNDARY\n"+"".join(f"{q}, {k}, {k}\n" for k, g in ((1, "X0"), (2, "Y0"), (3, "Z0")) for q in on(g) if q not in held)          # planes of symmetry
for s in steps: t += f"*STEP, NLGEOM, INC=200\n*STATIC\n{1. if shell else .2}, 1.\n*BOUNDARY\n"+"".join(f"{q}, {k+1}, {k+1}, {v:.12g}\n" for q in held for k, v in enumerate(move(X[q-1], s)))+"*NODE FILE, FREQUENCY=1000\nU, RF\n*END STEP\n"
name = f"{pre}_{kind}_{el}"; run(name, t); U, F = fields(name, "DISP"), fields(name, "FORC"); T, out = [], []; hold = np.array(on("INNER") if shell else on("TOP"))
for s, (_, k, d), (_, kf, f) in zip(steps, U, F):
    a = {q: i for i, q in enumerate(k)}; b = {q: i for i, q in enumerate(kf)}; y = X[hold-1]+d[[a[q] for q in hold], :3]; f = f[[b[q] for q in hold], :3]; T.append(float(s))
    out.append(float((f*y/np.linalg.norm(y, axis=1)[:, None]).sum()/(np.pi/2*s**2)) if shell else (float((y[:, 0]*f[:, 1]-y[:, 1]*f[:, 0]).sum()), float(f[:, 2].sum())))
d = dict(element=el, unknowns=3*len(X), completed=len(out) == NS, steps=T)
if shell and out: ex = [shell_pressure(s) for s in T]; d.update(pressure=out, exact=ex, error=out[-1]/ex[-1]-1)
elif out: ex = [(torque(s), end_force(s)) for s in T]; d.update(torque=[o[0] for o in out], force=[o[1] for o in out], torque_error=out[-1][0]/ex[-1][0]-1, force_error=out[-1][1]/ex[-1][1]-1)
save(f"rivlin_{name}", **d)
