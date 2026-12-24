"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import to_mail, write
for n in (6, 9): write(f"bar{n}.msh", lambda s, t: (3.2e-3*s, 32.4e-3*t, 0), n, 8*n, "quad8", None, np.linspace(0, 1, 8*n+1)**1.25)
