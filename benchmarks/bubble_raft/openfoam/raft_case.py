"""OpenFOAM case of the bubble raft, from the dam-break tutorial. python raft_case.py CELLS_PER_DIAMETER DIR"""
import re, shutil, sys
from raft_setup import *
n, d = int(sys.argv[1]), sys.argv[2]; shutil.copytree("base", d); shutil.copytree(d+"/0.orig", d+"/0"); H = "FoamFile { version 2.0; format ascii; class %s; object %s; }\n"; w = lambda f, c, s: open(f"{d}/{f}", "w").write(H % (c, f.split("/")[-1])+s)
def sub(f, *ab):
    s = open(f"{d}/{f}").read()
    for a, b in ab: s, k = re.subn(a, b, s); assert k, (f, a)
    open(f"{d}/{f}", "w").write(s)
al = liquid(n); ny, nx = al.shape
w("system/blockMeshDict", "dictionary", f"scale 1; vertices ((0 0 0)({LX} 0 0)({LX} {LY} 0)(0 {LY} 0)(0 0 .001)({LX} 0 .001)({LX} {LY} .001)(0 {LY} .001)); blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1)); edges (); boundary (left {{type cyclic; neighbourPatch right; faces ((0 4 7 3));}} right {{type cyclic; neighbourPatch left; faces ((1 2 6 5));}} floor {{type wall; faces ((0 1 5 4));}} open {{type patch; faces ((3 7 6 2));}} fb {{type empty; faces ((0 3 2 1)(4 5 6 7));}}); mergePatchPairs ();\n")
b = lambda f, o: f"boundaryField {{ left {{type cyclic;}} right {{type cyclic;}} floor {{{f}}} open {{{o}}} fb {{type empty;}} }}\n"
w("0/alpha.water", "volScalarField", f"dimensions [0 0 0 0 0 0 0]; internalField nonuniform List<scalar> {al.size} ("+" ".join("%.6g" % a for a in al.ravel())+");\n"+b("type zeroGradient;", "type inletOutlet; inletValue uniform 0; value uniform 0;")); w("0/U", "volVectorField", "dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);\n"+b("type slip;", "type pressureInletOutletVelocity; value uniform (0 0 0);")); w("0/p_rgh", "volScalarField", "dimensions [1 -1 -2 0 0 0 0]; internalField uniform 0;\n"+b("type fixedFluxPressure; value uniform 0;", "type totalPressure; p0 uniform 0;"))
sub("system/controlDict", (r'#sinclude   "sampling"', ""), (r"endTime         1;", f"endTime {TEND};"), (r"writeInterval   0.05", "writeInterval .01"), (r"maxCo           1", "maxCo .3"), (r"maxAlphaCo      1", "maxAlphaCo .3"), (r"maxDeltaT       1;", "maxDeltaT .001;"), (r"deltaT          0.001", "deltaT 1e-5"), (r"timePrecision   6", "timePrecision 8"))
sub("constant/g", (r"\(0 -9.81 0\)", f"(0 -{G} 0)")); sub("constant/transportProperties", (r"nu              1e-06;\n    rho             1000;", f"nu {MU/RHO:.6g};\n    rho {RHO};"), (r"nu              1.48e-05;\n    rho             1;", f"nu {MUG/RHOG:.6g};\n    rho {RHOG};"), (r"sigma            0.07;", f"sigma {SIG};"))
sub("system/fvSolution", (r"momentumPredictor   no;", "momentumPredictor yes;"), (r"\n    U\n", "\n    \"U.*\"\n"))
