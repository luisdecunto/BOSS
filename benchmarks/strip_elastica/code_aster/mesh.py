"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import to_mail, write
for n in (10, 20): write(f"strip{n}.msh", lambda s, t: (10*s, t, 0), n, 1, "quad8")
