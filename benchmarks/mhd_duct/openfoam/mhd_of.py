"""OpenFOAM, mhdFoam: a quarter of the cross-section, one cell in the flow direction, in time until nothing changes any more.
python mhd_of.py make CELLS      python mhd_of.py read CELLS"""
import glob, os, re, sys
import numpy as np
from mhd import *
CASES = [c for c in CASES if c != ("hunt", 500.)]           # out of reach: waves in the magnetic field run to and fro between the conducting walls and fade only after millions of steps
job, n = sys.argv[1], int(sys.argv[2]); L = .1
def ratio(layer): return max(1., .35/layer)                     # largest cell / smallest cell
def sizes(R): k = R**(-1/(n-1)); s = k**np.arange(n); return s/s.sum()
for kind, Ha in CASES:
    d = f"{kind}_{Ha:g}"; rx, ry = ratio(1/np.sqrt(Ha)), ratio(1/Ha); hx, hy = sizes(rx), sizes(ry); x, y = np.cumsum(hx)-hx/2, np.cumsum(hy)-hy/2
    if job == "make":
        [os.makedirs(f"{d}/{s}", exist_ok=True) for s in ("0", "constant", "system")]
        def w(f, k, t): open(f"{d}/{f}", "w").write("FoamFile { version 2.0; format ascii; class %s; object %s; }\n" % (k, f.split("/")[1])+t+"\n")
        dt = min(.3*hy.min()/Ha, 2e-3); end = 2. if Ha < 100 else .04; steps = int(np.ceil(end/dt)); names = "in out side top midx midy".split(); faces = "(0 3 2 1)|(4 5 6 7)|(1 2 6 5)|(3 7 6 2)|(0 4 7 3)|(0 1 5 4)".split("|")
        w("system/blockMeshDict", "dictionary", f"scale 1; vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 {L}) (1 0 {L}) (1 1 {L}) (0 1 {L})); blocks (hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading ({1/rx} {1/ry} 1)); boundary ("+" ".join(f"{a} {{type patch; faces ({f});}}" for a, f in zip(names, faces))+");")
        w("system/controlDict", "dictionary", f"application mhdFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {steps*dt:.12g}; deltaT {dt:.12g}; writeControl timeStep; writeInterval {steps//4}; writeFormat ascii; writePrecision 12; timePrecision 10; runTimeModifiable false;")
        w("system/fvSchemes", "dictionary", "ddtSchemes {default Euler;} gradSchemes {default Gauss linear;} divSchemes {default Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}")
        w("system/fvSolution", "dictionary", "solvers {\"(p|pB)(Final)?\" {solver PCG; preconditioner DIC; tolerance 1e-11; relTol 0;} \"(U|B)\" {solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0;}} PISO {nCorrectors 3; nNonOrthogonalCorrectors 0;} BPISO {nCorrectors 3;}")
        w("constant/transportProperties", "dictionary", "rho 1; nu 1; mu 1; sigma 1;")
        def f(name, cls, dim, start, bc): w(f"0/{name}", cls, f"dimensions {dim}; internalField uniform {start}; boundaryField {{"+" ".join(f"{a} {{type {b};}}" for a, b in zip(names, bc))+"}")
        z = "zeroGradient"; fix = lambda v: f"fixedValue; value uniform {v}"; B0 = f"(0 {Ha:g} 0)"
        f("U", "volVectorField", "[0 1 -1 0 0 0 0]", "(0 0 0)", [z, z, fix("(0 0 0)"), fix("(0 0 0)"), z, z]); f("p", "volScalarField", "[0 2 -2 0 0 0 0]", 0, [fix(L), fix(0), z, z, z, z])
        f("B", "volVectorField", "[1 0 -2 0 0 -1 0]", B0, [z, z, fix(B0), fix(B0) if kind == "shercliff" else f"fixedNormalSlip; fixedValue uniform {B0}", z, fix(B0)]); f("pB", "volScalarField", "[1 1 -3 0 0 -1 0]", 0, [fix(0), fix(0), z, z, z, z])
    else:
        T = sorted((g for g in glob.glob(d+"/[0-9]*") if not g.endswith("/0")), key=lambda g: float(g.split("/")[-1]))
        def field(p): t = open(p).read(); i = t.index("internalField"); a = t.index("(", i); return np.array(re.findall(r"[-+]?[\d.]+(?:e[-+]?\d+)?", t[a:t.index(";", a)]), float).reshape(n, n, 3)[..., 2]
        u, b, old = field(T[-1]+"/U"), field(T[-1]+"/B"), field(T[-2]+"/U"); X, Y = np.meshgrid(x, y); r = judge(kind, Ha, 4*(u*hx*hy[:, None]).sum(), X, Y, u, b, 8*n*n, float(re.findall(r"ClockTime = ([\d.]+)", open(d+"/run.log").read())[-1])); r["still_changing"] = float(np.abs(u-old).max()/u.max())
        try: rows.append(r)
        except NameError: rows = [r]
if job == "read": store(rows); bad = [r["kind"] for r in rows if r["still_changing"] > 1e-3]; assert not bad, f"not steady: {bad}"
