"""CalculiX: the beam under its weight, quadratic tetrahedra, built-in direct solver (SPOOLES) on one processor core. python beam.py CELL_SIZE"""
import os, sys, time; sys.path.insert(0, os.environ["BLOSS_LIB"])
from ccx_common import *
h = sys.argv[1]; X, G = read_gmsh(f"beam_{h}.msh"); clamp = sorted(set(G["CLAMP"][1].ravel())); end = sorted(set(G["END"][1].ravel()))
t = nodes(X)+elements("C3D10", "BEAM", G["BODY"][1][:, ORDER[11]])+nset("CLAMP", clamp)+"*MATERIAL, NAME=M\n*ELASTIC\n1., .3\n*SOLID SECTION, ELSET=BEAM, MATERIAL=M\n*BOUNDARY\nCLAMP, 1, 3\n*STEP\n*STATIC\n*DLOAD\nBEAM, BZ, -1e-4\n*NODE FILE\nU\n*END STEP\n"
t0 = time.time(); assert run("beam_"+h, t); w = time.time()-t0; _, k, d = fields("beam_"+h, "DISP")[0]; save("beam_"+h, tip=float(d[np.isin(k, end), 2].min()), solve_s=w, unknowns=3*len(X))
