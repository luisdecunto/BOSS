"""OpenFOAM cases built from its dam-break tutorial. slosh n: tank 1 m, water 0.5 m, tilted start, slip walls. dam f: tutorial geometry (column, step in the way) with f times finer cells."""
import os, re, shutil, sys
import numpy as np
T = "base"; kind, n, d = sys.argv[1], int(sys.argv[2]), sys.argv[3]; shutil.copytree(T, d); shutil.copytree(d+"/0.orig", d+"/0")
def sub(f, *ab):
    s = open(f"{d}/{f}").read()
    for a, b in ab: s, k = re.subn(a, b, s); assert k, (f, a)
    open(f"{d}/{f}", "w").write(s)
sub("system/controlDict", (r'#sinclude   "sampling"', ""))
if kind == "dam": sub("system/blockMeshDict", (r"hex (\([\d ]+\)) \((\d+) (\d+) 1\)", lambda g: f"hex {g[1]} ({int(g[2])*n} {int(g[3])*n} 1)")); sub("system/controlDict", (r"writeInterval   0.05", "writeInterval   0.01"), (r"endTime         1;", "endTime         1.2;"), (r"maxCo           1", "maxCo           0.5"), (r"maxAlphaCo      1", "maxAlphaCo      0.5"))
else:
    ny = int(.8*n); H = "FoamFile { version 2.0; format ascii; class %s; object %s; }\n"
    open(d+"/system/blockMeshDict", "w").write(H % ("dictionary", "blockMeshDict")+f"scale 1; vertices ((0 0 0)(1 0 0)(1 .8 0)(0 .8 0)(0 0 .01)(1 0 .01)(1 .8 .01)(0 .8 .01)); blocks (hex (0 1 2 3 4 5 6 7) ({n} {ny} 1) simpleGrading (1 1 1)); edges (); boundary (walls {{type wall; faces ((0 4 7 3)(1 2 6 5)(0 1 5 4));}} atmosphere {{type patch; faces ((3 7 6 2));}} fb {{type empty; faces ((0 3 2 1)(4 5 6 7));}}); mergePatchPairs ();\n")
    x, dy = (np.arange(n*8)+.5)/(n*8), .8/ny; eta = (.5+.02*np.cos(np.pi*x)).reshape(n, 8); al = np.array([np.clip((eta-j*dy)/dy, 0, 1).mean(1) for j in range(ny)]).ravel(); bc = lambda w, a: "boundaryField { walls {%s} atmosphere {%s} fb {type empty;} }\n" % (w, a)
    open(d+"/0/alpha.water", "w").write(H % ("volScalarField", "alpha.water")+f"dimensions [0 0 0 0 0 0 0]; internalField nonuniform List<scalar> {len(al)} ("+" ".join("%.6g" % a for a in al)+");\n"+bc("type zeroGradient;", "type inletOutlet; inletValue uniform 0; value uniform 0;"))
    open(d+"/0/U", "w").write(H % ("volVectorField", "U")+"dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);\n"+bc("type slip;", "type pressureInletOutletVelocity; value uniform (0 0 0);")); open(d+"/0/p_rgh", "w").write(H % ("volScalarField", "p_rgh")+"dimensions [1 -1 -2 0 0 0 0]; internalField uniform 0;\n"+bc("type fixedFluxPressure; value uniform 0;", "type totalPressure; p0 uniform 0;"))
    sub("system/controlDict", (r"writeInterval   0.05", "writeInterval   0.02"), (r"endTime         1;", "endTime         5;"), (r"maxCo           1", "maxCo           0.2"), (r"maxAlphaCo      1", "maxAlphaCo      0.2"), (r"maxDeltaT       1;", "maxDeltaT       0.005;")); sub("system/fvSchemes", (r"default         Euler;", "default CrankNicolson 0.9;"))
