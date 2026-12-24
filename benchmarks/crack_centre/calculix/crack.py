"""CalculiX, plate with a centre crack (half length 0.5 of the half width), plane strain, one quarter. The stress intensity comes from the energy that the plate gives off when the crack gets a little longer (two runs). Reference: Tada's formula (0.1 %). python crack.py CELLS"""
import math, os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
n = int(sys.argv[1]); E, nu, s, a, da = 2.1e11, .3, 1e8, .5, .005; g0 = np.geomspace(.004*10/n, .5, n); up = np.r_[0, np.geomspace(.004*10/n, 3, 2*n)]
def energy(a, name):                                         # in a quarter of the plate; cells shrink towards the tip
    x = np.r_[a-np.r_[0, g0][::-1]*a/.5, a+g0*(1-a)/.5]; X, C, N = quad8(lambda q, r: (np.interp(q*2*n, range(2*n+1), x), np.interp(r*2*n, range(2*n+1), up), 0), 2*n, 2*n); I = range(4*n+1); top = [N[i, 4*n] for i in I]
    assert run(name, nodes(X)+elements("CPE8R", "PLATE", C)+nset("LEFT", [N[0, j] for j in I])+nset("LIG", [N[i, 0] for i in I if i >= 2*n])+f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, {nu}\n*SOLID SECTION, ELSET=PLATE, MATERIAL=M\n1.\n*BOUNDARY\nLEFT, 1, 1\nLIG, 2, 2\n*STEP\n*STATIC\n*DLOAD\n"+"".join(f"{(2*n-1)*2*n+i+1}, P3, {-s}\n" for i in range(2*n))+"*NODE FILE, OUTPUT=2D\nU\n*END STEP\n")
    _, k, d = fields(name, "DISP")[0]; b = {q: i for i, q in enumerate(k)}; u, xt = np.array([d[b[q], 1] for q in top]), X[np.array(top)-1, 0]; return s/2*sum((xt[i+2]-xt[i])/6*(u[i]+4*u[i+1]+u[i+2]) for i in range(0, 4*n, 2)), len(X)
(e1, _), (e2, m) = energy(a-da, "crack_a"), energy(a+da, "crack_b"); G = 2*(e2-e1)/(2*da); K = s*math.sqrt(math.pi*a)*(1-.025*a**2+.06*a**4)/math.sqrt(math.cos(math.pi*a/2)); KG = math.sqrt(E*G/(1-nu**2)); save(f"crack_{n}", unknowns=2*m, K_from_energy=KG, K_reference=K, error=KG/K-1)
