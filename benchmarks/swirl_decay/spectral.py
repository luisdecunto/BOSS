"""Reference: Fourier series in the full box, 2/3 rule, Runge-Kutta steps of fourth order. python spectral.py N > data/spectral.csv      N = 128: 40 min on 4 processors"""
import sys, time
import numpy as np
from scipy.fft import rfftn, irfftn
from swirl import *
N = int(sys.argv[1]); DT = float(sys.argv[2]) if len(sys.argv) > 2 else .01; kw = dict(axes=(1, 2, 3), workers=-1); x = 2*np.pi*np.arange(N)/N; X = np.meshgrid(x, x, x, indexing="ij"); U = rfftn(np.stack(START(*X)), **kw); k = np.fft.fftfreq(N, 1/N); K = np.stack(np.meshgrid(k, k, np.arange(N//2+1.), indexing="ij")); K2 = (K**2).sum(0); keep = (np.abs(K) < N/3).all(0); P = K/np.where(K2 == 0, 1, K2); w = np.where((K[2] == 0) | (K[2] == N//2), 1., 2.)/N**6; E = np.exp(-K2*DT/2/RE); t0 = time.time()
def rhs(U): W = 1j*np.stack([K[1]*U[2]-K[2]*U[1], K[2]*U[0]-K[0]*U[2], K[0]*U[1]-K[1]*U[0]]); u, o = irfftn(U, s=(N,)*3, **kw), irfftn(W, s=(N,)*3, **kw); F = rfftn(np.stack([u[1]*o[2]-u[2]*o[1], u[2]*o[0]-u[0]*o[2], u[0]*o[1]-u[1]*o[0]]), **kw)*keep; return F-P*(K*F).sum(0)
print(f"# Taylor-Green vortex, Re = {RE:g}, own spectral calculation: {N}^3 points, steps of {DT}"); print("time,energy,enstrophy"); n = round(END/DT); every = round(.05/DT)
for i in range(n+1):
    if i % every == 0: q = np.abs(U)**2; print(f"{i*DT:.3f},{(q.sum(0)*w).sum()/2:.9f},{(q.sum(0)*K2*w).sum()/2:.8f}", flush=True); i % (20*every) == 0 and print(i*DT, f"{time.time()-t0:.0f} s", file=sys.stderr, flush=True)
    if i < n: a = rhs(U); b = rhs(E*(U+DT/2*a)); c = rhs(E*U+DT/2*b); d = rhs(E*E*U+DT*E*c); U = E*E*U+DT/6*(E*E*a+2*E*(b+c)+d)          # friction exactly, through the factor E
