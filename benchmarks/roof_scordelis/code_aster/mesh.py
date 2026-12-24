"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import to_mail, write
for n in (12, 24, 48): write(f"roof{n}.msh", lambda s, t: (25*np.sin(np.radians(40)*s), 25*t, 25*np.cos(np.radians(40)*s)), n, n, "tri3"); write(f"plate{n}.msh", lambda s, t: (s, t, 0), n, n, "tri3")
