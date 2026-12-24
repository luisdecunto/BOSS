"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
import numpy as np
from grid import to_mail, write
for n in (10, 20):                                # quarter of a plate, crack half length 0.5 of the half width; cells shrink towards the tip
    g = np.r_[0, np.geomspace(.004*10/n, .5, n)]; write(f"crack{n}.msh", lambda s, t: (s, 3*t, 0), 2*n, 2*n, "quad8", np.r_[.5-g[::-1], .5+g[1:]], np.r_[0, np.geomspace(.004*10/n, 3, 2*n)]/3, (("LIP", "S", 0, n), ("LIG", "S", n, 2*n))); to_mail(f"crack{n}.msh", f"crack{n}.mail")
