"""Meshes for MFEM (run in an environment with gmsh). python mesh.py [CELL_SIZE_FACTOR]"""
import sys
from magnet import CASES, mesh
for d in sorted({c[0] for c in CASES}): mesh(d, f"wire_{d:g}.msh", float(sys.argv[1]) if len(sys.argv) > 1 else 1.).finalize()
