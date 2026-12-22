"""Thick tube (radii 1 and 2) under inner pressure, no change of length, that creeps by Norton's law: rate = A s^n (s = von Mises stress). Steady state, exact."""
import numpy as np
A0, B0, PR, N, A, E, NU = 1., 2., 100., 5., 1e-14, 1.5e5, .3          # radii, pressure [MPa], Norton exponent, A [1/(MPa^n h)], stiffness [MPa]
W = (B0/A0)**(2/N)-1
def sr(r): return -PR/W*((B0/r)**(2/N)-1)
def st(r): return PR/W*((2/N-1)*(B0/r)**(2/N)+1)
def mises(r): return np.sqrt(3)/2*(st(r)-sr(r))                              # the axial stress is the mean of the other two
def speed(r): return np.sqrt(3)/2*A*(np.sqrt(3)/N*PR/W)**N*B0**2/r           # radial speed of a point [length/h]: v r = constant, because creep keeps the volume
def lame_t(r): return PR*A0**2/(B0**2-A0**2)*(1+B0**2/r**2)                  # hoop stress before any creep
TEND = 40*mises(A0)/E/(A*mises(A0)**N)                                       # long compared with the time in which the stress relaxes
if __name__ == "__main__": r = np.linspace(1, 2, 5); print("hoop", st(r), "elastic", lame_t(r), "mises", mises(r), "speed", speed(1.), "end [h]", TEND)
