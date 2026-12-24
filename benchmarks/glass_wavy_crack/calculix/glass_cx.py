"""CalculiX: thermal stress in the cracked strip, one step for each place of the water surface, quadratic triangles, plane stress. python glass_cx.py start|8.44|9.52"""
import contextlib, io, os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
from glass import *
def solve(name, g, L, fronts, P):
    g.finalize(); X, Q = read_gmsh(name+".msh"); C = Q["GLASS"][1]; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))+1; T = [temperature(X[:, 0], f, P) for f in fronts]
    steps = "".join("*STEP\n*STATIC\n*TEMPERATURE\n"+"\n".join("%d, %.10g" % (i+1, v) for i, v in enumerate(t))+"\n*NODE FILE, OUTPUT=2D, NSET=TIP\nU\n*END STEP\n" for t in T)
    with contextlib.redirect_stdout(io.StringIO()): ok = run(name, nodes(X)+nset("TIP", np.where(abs(X[:, 0]-L+3) < .1)[0]+1)+elements("CPS6", "GLASS", C)+f"*MATERIAL, NAME=M\n*ELASTIC\n1., {NU}\n*EXPANSION, ZERO=0.\n1.\n*SOLID SECTION, ELSET=GLASS, MATERIAL=M\n.01\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, 0.\n*BOUNDARY\n{at(L, -1)}, 1, 2\n{at(L, 1)}, 1, 1\n"+steps)
    assert ok, name; R = fields(name, "DISP"); return X[R[0][1]-1, :2], np.array([d[:, :2] for _, _, d in R])
if __name__ == "__main__": main(solve)
