"""Mesh for this case (run in an environment with numpy). python mesh.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from grid import write
n = int(sys.argv[1]); write(f"block{n}.msh", lambda s, t: (1-(1-s)**1.6, t, 0), n, n, "quad8")
