"""CalculiX: solves the beam for the present crack, quadratic triangles, plane strain. python crack_cx.py [TEST ...]"""
import contextlib, io, os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
import holes
from holes import *
def solve(name, g):
    g.finalize(); X, Q = read_gmsh(name+".msh"); C = Q["BEAM"][1]; at = lambda x, y: int(np.argmin(np.hypot(X[:, 0]-x, X[:, 1]-y)))+1
    with contextlib.redirect_stdout(io.StringIO()): ok = run(name, nodes(X)+elements("CPE6", "BEAM", C)+f"*MATERIAL, NAME=M\n*ELASTIC\n{holes.E}, {NU}\n*SOLID SECTION, ELSET=BEAM, MATERIAL=M\n*BOUNDARY\n{at(1, 0)}, 1, 2\n{at(19, 0)}, 2, 2\n*STEP\n*STATIC\n*CLOAD\n{at(10, H)}, 2, -1.\n*NODE FILE, OUTPUT=2D\nU\n*END STEP\n")
    assert ok, name; _, k, d = fields(name, "DISP")[0]; return X[k-1, :2], d[:, :2]
if __name__ == "__main__": t0 = time.time(); judge({t: grow(t, solve) for t in sys.argv[1:] or TESTS}, time.time()-t0)
