"""CalculiX: natural frequencies and buckling of a simply supported plate with shell cells of eight nodes. python plate.py CELLS [KIND]
CalculiX turns a shell into one layer of solid cells, so the plate also shears a little; the exact values are for a thin plate without shear."""
import math, os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
n, kind = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "S8R"; E, nu, h, rho = 2.1e11, .3, .01, 7800.; N = {}; X = []
def node(i, j):
    if (i, j) not in N: X.append((i/2/n, j/2/n, 0)); N[i, j] = len(X)
    return N[i, j]
C = [[node(2*i+a, 2*j+b) for a, b in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))] for j in range(n) for i in range(n)]; X = np.array(X, float); on = lambda k, v: [q+1 for q, p in enumerate(X) if abs(p[k]-v) < 1e-9]; W, O, S, T = on(0, 0), on(0, 1), on(1, 0), on(1, 1)
# held at the edges: no deflection, and no turning along the edge, as in the theory of thin plates
head = nodes(X)+elements(kind, "PLATE", C)+nset("W", W)+nset("O", O)+nset("S", S)+nset("T", T)+nset("CORNER", [N[0, 0]])+f"""*MATERIAL, NAME=STEEL
*ELASTIC
{E}, {nu}
*DENSITY
{rho}
*SHELL SECTION, ELSET=PLATE, MATERIAL=STEEL
{h}
*BOUNDARY
W, 3, 4
O, 3, 4
S, 3, 3
S, 5, 5
T, 3, 3
T, 5, 5
"""
edge = {}                                                    # a load of 1 N/m on the right edge as forces on the nodes (1/6, 4/6, 1/6 of each cell)
for j in range(n):
    for k, w in ((2*j, 1), (2*j+1, 4), (2*j+2, 1)): edge[N[2*n, k]] = edge.get(N[2*n, k], 0)-w/6/n
D = E*h**3/12/(1-nu**2); ex = sorted(math.pi/2*(a*a+b*b)*math.sqrt(D/rho/h) for a in range(1, 5) for b in range(1, 5))[:6]; r = {}
def numbers(name, head):
    """the table of eigenvalues in the .dat file"""
    L = open(name+".dat").read().split("\n"); i = next(i for i, l in enumerate(L) if head in l.replace(" ", "")); return [l.split() for l in L[i+1:] if l.split() and l.split()[0].isdigit()]
hold = "*BOUNDARY\nALL, 1, 2\nALL, 6, 6\n"                    # only bending modes
if run("freq", head+hold+"*STEP\n*FREQUENCY\n6\n*NODE FILE, OUTPUT=2D\nU\n*END STEP\n"):
    f = [float(q[3]) for q in numbers("freq", "EIGENVALUEOUTPUT")][:6]; r.update(freq=f, freq_exact=ex, freq_max_error=max(abs(a/b-1) for a, b in zip(f, ex)))
if run("buckle", head+"*BOUNDARY\nW, 1, 1\nCORNER, 2, 2\n*STEP\n*BUCKLE\n3, 1e-4\n*CLOAD\n"+"".join(f"{a}, 1, {v:.12g}\n" for a, v in edge.items())+"*NODE FILE, OUTPUT=2D\nU\n*END STEP\n"):
    c = [float(q[1]) for q in numbers("buckle", "BUCKLINGFACTOROUTPUT")]; e = 4*math.pi**2*D; r.update(critical=min(map(abs, c)), exact=e, error=min(map(abs, c))/e-1, all=c)
save(f"plate_{n}", unknowns=6*len(X), **r)
