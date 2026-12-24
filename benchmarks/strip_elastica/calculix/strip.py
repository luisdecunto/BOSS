"""CalculiX, shell cells with large rotation: a flat strip bent by an end force that keeps its direction. Reference: the exact elastica (inextensible strip), solved here. python strip.py CELLS"""
import math, os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from scipy.integrate import solve_bvp
n = int(sys.argv[1]); E, L, h, P, NT = 1.2e6, 10., .1, 4., 20; X, C, N = quad8(lambda s, t: (L*s, t, 0), n, 1); clamp = [N[0, j] for j in range(3)]; end = [N[2*n, j] for j in range(3)]
t = nodes(X)+elements("S8", "STRIP", C)+nset("CLAMP", clamp)+f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, 0.\n*SHELL SECTION, ELSET=STRIP, MATERIAL=M\n{h}\n*BOUNDARY\nCLAMP, 1, 3\nCLAMP, 5, 5\n*STEP, NLGEOM, INC=1000\n*STATIC\n.002, 1., 1e-6, {1/NT}\n*CLOAD\n"+"".join(f"{a}, 3, {v:.12g}\n" for a, v in edge_load(end, P))+"*NODE FILE, OUTPUT=2D\nU\n*END STEP\n"
assert run("strip", t); U = fields("strip", "DISP"); tt = [q[0] for q in U]; d = [q[2][list(q[1]).index(end[0])] for q in U]; dx, dz = [float(q[0]) for q in d], [float(q[2]) for q in d]; EI = E*h**3/12
def tip(p): q = solve_bvp(lambda s, y: np.vstack([y[1], -p*np.cos(y[0])/EI, np.cos(y[0]), np.sin(y[0])]), lambda a, b: np.array([a[0], b[1], a[2], a[3]]), np.linspace(0, L, 101), np.vstack([np.linspace(0, min(1.2, p/3), 101), np.zeros(101), np.linspace(0, L, 101), np.zeros(101)]), tol=1e-8, max_nodes=20000); return float(q.y[2, -1]-L), float(q.y[3, -1])
ex = [tip(P*a) for a in tt]; err = max(math.hypot(a-c, b-e) for a, b, (c, e) in zip(dx, dz, ex))/L
save(f"strip_{n}", unknowns=6*len(X), tip_dx=dx[-1], tip_dz=dz[-1], exact_dx=ex[-1][0], exact_dz=ex[-1][1], max_error_over_length=err, t=tt, dx=dx, dz=dz, ex=ex)
