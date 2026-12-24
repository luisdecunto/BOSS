"""Mesh for this case (run in an environment with numpy). python mesh.py CELLS"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from grid import write
n = int(sys.argv[1]); write(f"wall{n}.msh", lambda s, t: (s-.5, .2*t, 0), n, 2, "quad8")
