"""CalculiX: shell cells of eight nodes. It turns a shell into one layer of solid cells, so the plate also shears a little; it is made very thin (1/200 of its side). python chladni_cx.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from chladni import *
n, h = int(sys.argv[1]), 1/200; N = {}; X = []
def node(i, j):
    if (i, j) not in N: X.append((i/2/n, j/2/n, 0)); N[i, j] = len(X)
    return N[i, j]
C = [[node(2*i+a, 2*j+b) for a, b in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))] for j in range(n) for i in range(n)]; X = np.array(X, float)
def run_plate(nu, count):
    name = f"plate{nu:g}"; assert run(name, nodes(X)+elements("S8R", "PLATE", C)+f"*MATERIAL, NAME=M\n*ELASTIC\n{12*(1-nu**2)/h**3:.10g}, {nu}\n*DENSITY\n{1/h:.10g}\n*SHELL SECTION, ELSET=PLATE, MATERIAL=M\n{h}\n*BOUNDARY\nALL, 1, 2\nALL, 6, 6\n*STEP\n*FREQUENCY\n{count+3}\n*NODE FILE, OUTPUT=2D\nU\n*END STEP\n")
    L = open(name+".dat").read().split("\n"); i = next(i for i, l in enumerate(L) if "EIGENVALUEOUTPUT" in l.replace(" ", "")); w = [float(q.split()[2]) for q in L[i+1:] if q.split() and q.split()[0].isdigit()][:count+3]; F = fields(name, "DISP"); out = []
    for a, (_, k, d) in zip(w, F):
        if a > 1.: z = np.zeros(len(X)+1); z[k] = d[:, 2]; out.append((a, np.array([[z[N[2*i, 2*j]] for j in range(n+1)] for i in range(n+1)])))
    return out[:count]
judge(run_plate, 3*len(X))
