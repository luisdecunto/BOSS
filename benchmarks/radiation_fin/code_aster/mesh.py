"""Meshes for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import write
from radiation import LONG, RB, THICK
write("fin.msh", lambda s, t: (LONG*s, THICK/2*t, 0), 150, 2, "quad8")
def disc(s, t):                                             # square to quarter disc without a point where cells meet at zero size
    x, y = s, t; m = max(x, y); r = np.hypot(x, y); q = m/r if r else 1; w = m**2; return RB*x*((1-w)*1+w*q), RB*y*((1-w)*1+w*q), 0
write("ball.msh", disc, 8, 8, "quad8")
