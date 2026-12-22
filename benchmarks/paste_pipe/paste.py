"""Thick liquids pushed through a pipe and a square duct. Stress = yield stress + K x (shear rate)^n; below the yield stress the liquid does not deform.
Pipe: radius 1, pressure gradient 2, so the stress at the wall is 1; K = 1. Duct: side 2, pressure gradient 1, K = 1, n = 1."""
import numpy as np
FLUIDS = {"sauce": (0., .4), "paste": (.3, 1.), "gel": (.4, .5)}                       # yield stress, n
G, SIDE = 2., 2.; DUCT = (0., .1, .2, .3, .4, .45, .5)                                 # yield stresses in the duct
STOP = SIDE/(2+np.sqrt(np.pi))                                                        # exact yield stress at which the duct stops (Mosolov and Miasnikov 1965)
def speed(r, ty, n): r = np.asarray(r, float); a = 1/n+1; return (np.maximum(1-ty, 0)**a-np.maximum(r-ty, 0)**a)/a
def flow(ty, n): x, w = np.polynomial.legendre.leggauss(60); r = ty+(1-ty)*(x+1)/2; return float(np.pi*((1-ty)/2*w*r**2*(r-ty)**(1/n)).sum())      # through the whole pipe
def newtonian_duct(): k = np.arange(1, 400, 2); return float(SIDE**4/12*(1-192/np.pi**5*(np.tanh(k*np.pi/2)/k**5).sum()))                             # duct with yield stress 0
if __name__ == "__main__": print({k: flow(*v) for k, v in FLUIDS.items()}, "duct", newtonian_duct(), "stops at", STOP, "Poiseuille check", flow(0., 1.), np.pi/4)
