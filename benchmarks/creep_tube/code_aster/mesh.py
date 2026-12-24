"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import to_mail, write
for n in (10, 20): write(f"tube{n}.msh", lambda s, t: (1+s, .2*t, 0), n, 2, "quad8")
