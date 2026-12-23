"""OpenFOAM case: the same six blocks as in the FEniCSx version, half of the channel. python make.py CELLS FOLDER
CELLS = cells on a quarter of the circle. Steady flow with simpleFoam, second order everywhere."""
import os, sys
from flow3d import *
n, d = int(sys.argv[1]), sys.argv[2]; [os.makedirs(f"{d}/{s}", exist_ok=True) for s in ("0", "constant", "system")]; HEAD = "FoamFile { version 2.0; format ascii; class %s; object %s; }\n"; nz = n; GZ = 3.
def w(f, k, t): open(f"{d}/{f}", "w").write(HEAD % (k, f.split("/")[1])+t+"\n")
P, key, B, arcs, F = [], {}, [], [], dict(inlet=[], outlet=[], walls=[], cylinder=[], middle=[])
def pt(p):
    k = tuple(np.round(p, 9))
    if k not in key: key[k] = len(P); P.append(k)
    return key[k]
for i, (f, ms, mt, g) in enumerate(blocks(n)):
    if i < 4: g = 25.                                       # thinner first layer at the cylinder than in FEniCSx: linear cells need it more
    q = [[pt((*f(s, t), z)) for s, t in ((0, 0), (1, 0), (1, 1), (0, 1))] for z in (0, H/2)]; flip = i == 4          # block 5 runs against x: turn it round so that it is right-handed
    if flip: q = [[k[1], k[0], k[3], k[2]] for k in q]; g = 1/g
    lo, hi = q; B.append(f"hex ({' '.join(map(str, lo+hi))}) ({ms} {mt} {nz}) simpleGrading ({g} 1 {GZ})"); face = lambda a, b: f"({lo[a]} {lo[b]} {hi[b]} {hi[a]})"; F["walls"].append("("+" ".join(map(str, lo[::-1]))+")"); F["middle"].append("("+" ".join(map(str, hi))+")")
    if i < 4: F["cylinder"].append(face(3, 0)); a = -np.pi/2+i*np.pi/2; arcs += [f"arc {k[0]} {k[3]} ({XC+RAD*np.cos(a):.10g} {YC+RAD*np.sin(a):.10g} {z:.10g})" for k, z in ((lo, 0), (hi, H/2))]
    if i in (0, 2): F["walls"].append(face(1, 2))
    if i > 3: F["walls"] += [face(0, 1), face(2, 3)]
    if i == 4: F["inlet"].append(face(3, 0))
    if i == 5: F["outlet"].append(face(1, 2))
kind = dict(walls="wall", cylinder="wall", middle="symmetryPlane"); w("system/blockMeshDict", "dictionary", f"scale 1; vertices ({' '.join('(%.10g %.10g %.10g)' % p for p in P)}); blocks ({' '.join(B)}); edges ({' '.join(arcs)}); boundary ({' '.join(f'{k} {{type {kind.get(k, chr(112)+chr(97)+chr(116)+chr(99)+chr(104))}; faces ({chr(32).join(v)});}}' for k, v in F.items())}); mergePatchPairs ();")
w("system/controlDict", "dictionary", f"application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 3000; deltaT 1; writeControl timeStep; writeInterval 3000; writeFormat ascii; writePrecision 8; timeFormat general; runTimeModifiable false; functions {{forces {{type forceCoeffs; libs (forces); writeControl timeStep; writeInterval 1; patches (cylinder); rho rhoInf; rhoInf 1; CofR ({XC} {YC} 0); liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); magUInf {MEAN}; lRef {2*RAD}; Aref {2*RAD*H/2}; writePrecision 10;}} centres {{type writeCellCentres; libs (fieldFunctionObjects); writeControl writeTime;}}}}")
w("system/fvSchemes", "dictionary", "ddtSchemes {default steadyState;} gradSchemes {default Gauss linear;} divSchemes {default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}")
w("system/fvSolution", "dictionary", "solvers {p {solver GAMG; smoother DICGaussSeidel; tolerance 1e-12; relTol .01;} U {solver PBiCGStab; preconditioner DILU; tolerance 1e-13; relTol .01;}} SIMPLE {consistent yes; nNonOrthogonalCorrectors 1; residualControl {p 1e-8; U 1e-8;}} relaxationFactors {equations {U .9;}}")
w("system/decomposeParDict", "dictionary", "numberOfSubdomains 2; method scotch;"); w("constant/transportProperties", "dictionary", "transportModel Newtonian; nu 1e-3;"); w("constant/turbulenceProperties", "dictionary", "simulationType laminar;")
ye = np.linspace(0, H, n+1); ze = H/2*grade(nz, 1) if GZ == 1 else H/2*(GZ**(np.arange(nz+1)/(nz-1))-1)/(GZ**(nz/(nz-1))-1); I = lambda x: H*x*x/2-x**3/3          # average of the inflow over each face, so that the flow rate is exact
wy, wz = np.diff(I(ye))/np.diff(ye), np.diff(I(ze))/np.diff(ze); U = 16*UM*np.outer(wz, wy).ravel()/H**4
w("0/U", "volVectorField", f"dimensions [0 1 -1 0 0 0 0]; internalField uniform (.2 0 0); boundaryField {{inlet {{type fixedValue; value nonuniform List<vector> {len(U)} ({' '.join(f'({a:.10g} 0 0)' for a in U)});}} outlet {{type zeroGradient;}} walls {{type noSlip;}} cylinder {{type noSlip;}} middle {{type symmetryPlane;}}}}")
w("0/p", "volScalarField", "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField {inlet {type zeroGradient;} outlet {type fixedValue; value uniform 0;} walls {type zeroGradient;} cylinder {type zeroGradient;} middle {type symmetryPlane;}}")
