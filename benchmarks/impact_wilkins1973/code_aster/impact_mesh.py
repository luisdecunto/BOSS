import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"]); import numpy as np
from grid import write
for L in ("23.47", "46.94"):
    for n in (5, 8): ny = int(round(float(L)/3.81*n*.9)); write(f"cyl_{L}_{n}.msh", lambda s, t: (3.81e-3*s, float(L)*1e-3*t, 0), n, ny, "quad8", None, np.linspace(0, 1, ny+1)**1.25)
