"""OpenFOAM (simpleFoam, second order, linearUpwind): N x N cells, finer at the walls. python cavity_of.py make N, then blockMesh and simpleFoam in the folders re*, then python cavity_of.py read"""
import re
from cavity import *
RE, F = (1000, 5000), 6.          # F: middle cell / wall cell
def faces(N): k = N//2; a = F**(np.arange(k)/(k-1)); a = np.r_[0, np.cumsum(a)]; a /= 2*a[-1]; return np.r_[a, 1-a[-2::-1]]
if sys.argv[1] == "make":
    N = int(sys.argv[2])
    for Re in RE:
        d = f"re{Re}"; [os.makedirs(f"{d}/{s}", exist_ok=True) for s in ("0", "constant", "system")]
        def w(f, k, t): open(f"{d}/{f}", "w").write("FoamFile { version 2.0; format ascii; class %s; object %s; }\n" % (k, f.split("/")[1])+t+"\n")
        G = f"((.5 .5 {F}) (.5 .5 {1/F}))"; w("system/blockMeshDict", "dictionary", f"scale 1; vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 .1) (1 0 .1) (1 1 .1) (0 1 .1)); blocks (hex (0 1 2 3 4 5 6 7) ({N} {N} 1) simpleGrading ({G} {G} 1)); boundary (lid {{type wall; faces ((3 7 6 2));}} walls {{type wall; faces ((0 4 7 3) (1 2 6 5) (0 1 5 4));}} sides {{type empty; faces ((0 3 2 1) (4 5 6 7));}});")
        end = 40000; w("system/controlDict", "dictionary", f"application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {end}; deltaT 1; writeControl timeStep; writeInterval {end}; purgeWrite 1; writeFormat ascii; writePrecision 10; runTimeModifiable false;")
        w("system/fvSchemes", "dictionary", "ddtSchemes {default steadyState;} gradSchemes {default Gauss linear;} divSchemes {default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}")
        w("system/fvSolution", "dictionary", "solvers {p {solver GAMG; smoother GaussSeidel; tolerance 1e-11; relTol .02;} U {solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol .01;}} SIMPLE {consistent yes; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; residualControl {p 1e-7; U 1e-8;}} relaxationFactors {equations {U .9;}}")
        w("constant/transportProperties", "dictionary", f"transportModel Newtonian; nu {1/Re:.10g};"); w("constant/turbulenceProperties", "dictionary", "simulationType laminar;"); w("0/U", "volVectorField", "dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0); boundaryField {lid {type fixedValue; value uniform (1 0 0);} walls {type noSlip;} sides {type empty;}}"); w("0/p", "volScalarField", "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField {lid {type zeroGradient;} walls {type zeroGradient;} sides {type empty;}}")
else:
    os.path.exists("cavity.json") and os.remove("cavity.json"); keep = {}
    for Re in RE:
        d = f"re{Re}"; T = max((q for q in os.listdir(d) if q.isdigit() and q != "0"), key=int); t = open(f"{d}/{T}/U").read(); a = t.index("(", t.index("internalField"))+1; U = np.array(t[a:t.index("boundaryField")].replace("(", " ").replace(")", " ").replace(";", " ").split(), float).reshape(-1, 3); N = round(len(U)**.5); U = U.reshape(N, N, 3); f = faces(N); c = (f[1:]+f[:-1])/2; h = np.diff(f); psi = np.c_[np.zeros(N), np.cumsum(U[..., 0].T*h, 1)]; psi = np.r_[np.zeros((1, N+1)), psi, np.zeros((1, N+1))]; X = np.r_[0, c, 1]          # flow through the faces below: speed x height
        L = open(f"{d}/run.log").read(); mid = lambda q: np.array([CubicSpline(c, z)(.5) for z in q]); um, vm = mid(U[..., 0]), mid(U[..., 1].T); judge(Re, X, f, psi, X, np.r_[0, um, 1], X, np.r_[0, vm, 0], float(re.findall(r"ExecutionTime = ([\d.]+)", L)[-1]), N*N, steps=int(T), settled="solution converged" in L); keep[f"psi{Re}"], keep["x"], keep["y"] = psi.astype("f4"), X, f
    np.savez_compressed("fields.npz", **keep)
