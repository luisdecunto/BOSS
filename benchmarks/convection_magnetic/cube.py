"""Cube of liquid metal between a hot wall (x = 0) and a cold wall (x = 1), in a magnetic field. All values and units from Gelfgat and Zikanov (2018), Computers & Fluids 175, 66-82 (free copy: arXiv:1805.04710): Ra = 1e6, Pr = 0.054, Ha = 100.
Table 4 of the paper: their two codes agree on these numbers on their finest grids."""
import numpy as np
RA, PR, HA = 1e6, .054, 100.; GR = RA/PR; NU, KAPPA = GR**-.5, GR**-.5/PR
FIELDS = dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1)); PAPER = dict(x=(4.52, .0065), y=(6.75, .025), z=(5.40, .011))       # heat flow (Nusselt number), energy of the flow
