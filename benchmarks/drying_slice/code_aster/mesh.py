"""Meshes for this case (run in an environment with numpy). python mesh.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from grid import write
from drying import HALF, RAD, SIZE
n = int(sys.argv[1]); g = lambda s: 1-(1-s)**1.5; write(f"slice{n}.msh", lambda s, t: (RAD*g(s), HALF*g(t), 0), 2*n, n, "quad8"); write(f"spot{n}.msh", lambda s, t: (SIZE*s, SIZE*t, 0), 2*n, 2*n, "quad4")
