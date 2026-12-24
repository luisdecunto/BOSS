"""Mesh for this case (run in an environment with numpy). python mesh.py CELLS_ALONG"""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from grid import write
from wave import L, R
write("bar.msh", lambda s, t: (R*s, L*t, 0), 1, int(sys.argv[1]), "quad8")
