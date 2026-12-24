"""Direct simulation of a channel at Re_tau 178 (no turbulence model), in units of friction velocity and half height. python dns.py NX NY NZ END DIR [LES_DIR]
Box 4 x 2 x 2. The flow rate is that of the DNS of Moser et al., so the friction is a result. Starts from the velocity of the LES run, scaled to the new flow rate."""
import os, re, shutil, sys
import numpy as np
nx, ny, nz = map(int, sys.argv[1:4]); end, d = float(sys.argv[4]), sys.argv[5]; src = sys.argv[6] if len(sys.argv) > 6 else "les_WALE"; RE = 178.12; M = np.loadtxt(os.environ["BLOSS_DATA"]+"/chan180.means"); UB = float(((M[1:, 2]+M[:-1, 2])/2*np.diff(M[:, 0])).sum()); r = 14.
shutil.copytree(os.environ["TUTORIAL"], d); shutil.rmtree(d+"/0.orig"); os.makedirs(d+"/0"); H = "FoamFile { version 2.0; format ascii; class %s; object %s; }\n"; w = lambda f, c, s: open(f"{d}/{f}", "w").write(H % (c, f.split("/")[-1])+s)
def sub(f, *ab):
    s = open(f"{d}/{f}").read()
    for a, b in ab: s, k = re.subn(a, b, s, flags=re.M); assert k, (f, a)
    open(f"{d}/{f}", "w").write(s)
sub("system/blockMeshDict", (r"\(40 25 30\) simpleGrading \(1  10.7028 1\)", f"({nx} {ny//2} {nz}) simpleGrading (1 {r} 1)"), (r"\(40 25 30\) simpleGrading \(1 -10.7028 1\)", f"({nx} {ny//2} {nz}) simpleGrading (1 {1/r:.8g} 1)"))
LZ, LX = float(os.environ.get("WIDTH", 2)), float(os.environ.get("LENGTH", 4))          # width and length of the box; TIGHT=1: solve the equations of each step more exactly
if LZ != 2: sub("system/blockMeshDict", (r"^(\s*\([\d.]+ [\d.]+) 2\)", lambda g: f"{g[1]} {LZ:g})"))
if LX != 4: sub("system/blockMeshDict", (r"^(\s*\()4 ([\d.]+ [\d.]+\))", lambda g: f"{g[1]}{LX:g} {g[2]}"))
if os.environ.get("TIGHT"): sub("system/fvSolution", (r"tolerance       1e-05;", "tolerance       1e-09;"), (r"tolerance       1e-06;", "tolerance       1e-07;"), (r"nCorrectors     2;", "nCorrectors     3;"))
sub("constant/turbulenceProperties", (r"^simulationType .*", "simulationType laminar;")); sub("constant/transportProperties", (r"^nu .*", f"nu {1/RE:.10g};")); sub("constant/fvOptions", (r"Ubar .*", f"Ubar ({UB:.8g} 0 0);"))
dt = .0018*64/nx*LX/4*float(os.environ.get("STEP", 1)); plane = lambda n, p, v: f"{n} {{ type cuttingPlane; planeType pointAndNormal; pointAndNormalDict {{ point {p}; normal {v}; }} interpolate false; }}"
sub("system/controlDict", (r"^endTime .*", f"endTime {end};"), (r"^deltaT .*", f"deltaT {dt:.6g};"), (r"^writeControl .*", "writeControl runTime;"), (r"^writeInterval .*", f"writeInterval {end/2};"), (r"        type            fieldAverage;", f"        type            fieldAverage; timeStart {end*.3:.6g};"), (r"^timePrecision .*", "timePrecision 8;"), (r"^functions\s*\{", "functions\n{\n    centres { type writeCellCentres; libs (fieldFunctionObjects); writeControl writeTime; }\n    slices { type surfaces; libs (sampling); writeControl runTime; writeInterval .03; surfaceFormat raw; fields (U); surfaces { "+plane("side", "(2 1 1.001)", "(0 0 1)")+" "+plane("floor", f"(2 {15/RE:.5g} 1)", "(0 1 0)")+" } }"))
def field(p): s = open(p).read(); return np.array(re.search(r"internalField\s+nonuniform List<\w+>\s*\d+\s*\(\n(.*?)\n\)\s*;", s, re.S)[1].replace("(", "").replace(")", "").split(), float)
t = sorted((a for a in os.listdir(src) if re.fullmatch(r"\d+", a) and a != "0"), key=int); p = f"{src}/{t[-1] if t else 0}/"; u = field(p+"U").reshape(-1, 3); X = np.stack([field(p+c) for c in ("Cx", "Cy", "Cz")], 1) if os.path.exists(p+"Cx") else None
gx, gy, gz = (np.unique(X[:, k].round(6)) for k in range(3)); o = np.lexsort((X[:, 0].round(6), X[:, 1].round(6), X[:, 2].round(6))); G = u[o].reshape(len(gz), len(gy), len(gx), 3)          # z, y, x
n = ny//2; q = r**(1/(n-1)); e = np.r_[0, np.cumsum(q**np.arange(n))]; e /= e[-1]; yc = (e[1:]+e[:-1])/2; yc = np.r_[yc, 2-yc[::-1]]; per = lambda g, L: np.r_[g[-1]-L, g, g[0]+L]
from scipy.interpolate import RegularGridInterpolator as RI
P = np.concatenate([G[-1:], G, G[:1]], 0); P = np.concatenate([P[:, :, -1:], P, P[:, :, :1]], 2); P = np.concatenate([0*P[:, :1], P, 0*P[:, :1]], 1); f = RI((per(gz, 2), np.r_[0, gy, 2], per(gx, 4)), P); xc, zc = (np.arange(nx)+.5)/nx*LX, (np.arange(nz)+.5)/nz*LZ
blocks = [np.stack(np.meshgrid(zc, b, xc, indexing="ij"), -1).reshape(-1, 3) for b in (yc[:n], yc[n:])]; V = np.concatenate([f(np.c_[b[:, 0] % 2, b[:, 1], b[:, 2] % 4]) for b in blocks]); V *= 1+(.1*(np.random.default_rng(0).random(V.shape)-.5) if (LZ, LX) != (2, 4) else 0); V *= UB/.13764
names = re.findall(r"^    (\w+)\s*\n    \{\s*\n\s*type\s+(\w+);", open(d+"/system/blockMeshDict").read(), re.M); bc = lambda s: "boundaryField {\n"+"\n".join(f"{a} {{type cyclic;}}" if k == "cyclic" else f"{a} {{{s}}}" for a, k in names)+"\n}\n"; assert len(names) >= 6, names
w("0/U", "volVectorField", f"dimensions [0 1 -1 0 0 0 0]; internalField nonuniform List<vector> {len(V)}\n(\n"+"\n".join("(%.6g %.6g %.6g)" % tuple(a) for a in V)+"\n)\n;\n"+bc("type noSlip;")); w("0/p", "volScalarField", "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;\n"+bc("type zeroGradient;")); print("DNS", nx*ny*nz, "cells, dt", dt, "steps", int(end/dt), "bulk", UB, "dy+ first", (e[1])*RE, "mid", (e[-1]-e[-2])*RE, names)
