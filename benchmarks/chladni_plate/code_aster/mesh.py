"""Mesh for this case (run in an environment with numpy)."""
import os, sys; sys.path.insert(0, os.environ["BLOSS_LIB"])
from grid import write
n = int(sys.argv[1]); write(f"plate{n}.msh", lambda s, t: (s, t, 0), n, n, "tri3")
