#!/bin/bash
# Laminar flow through a square duct (1 x 1 x 2, 20 x 20 x 40 cells, Re = 10) with two solvers of the same OpenFOAM installation.
# Both must give the same pressure drop, about 28.2 (exact: 28.45, in units of viscosity x mean speed / side^2). Needs only OpenFOAM: bash reproduce.sh [EMPTY FOLDER]
set -e; D=${1:-duct_test}; mkdir "$D"; cd "$D"
f() { mkdir -p "$(dirname "$1")"; { echo "FoamFile { version 2.0; format ascii; class $2; object $(basename "$1"); }"; cat; } > "$1"; }
for s in simpleFoam icoFoam; do
[ $s = icoFoam ] && { end=400; ddt=Euler; } || { end=2000; ddt=steadyState; }
mkdir $s; cd $s
f system/blockMeshDict dictionary <<X
scale 1; vertices ((0 0 0) (2 0 0) (2 1 0) (0 1 0) (0 0 1) (2 0 1) (2 1 1) (0 1 1));
blocks (hex (0 1 2 3 4 5 6 7) (40 20 20) simpleGrading (1 1 1));
boundary (inlet {type patch; faces ((0 4 7 3));} outlet {type patch; faces ((1 2 6 5));} walls {type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7));});
X
f system/controlDict dictionary <<X
application $s; startFrom startTime; startTime 0; stopAt endTime; endTime $end; deltaT 1; writeControl timeStep; writeInterval $end; writeFormat ascii; writePrecision 10; runTimeModifiable false;
functions {drop {type probes; libs (sampling); fields (p); writeControl timeStep; writeInterval 1; probeLocations ((1.425 .525 .525) (1.825 .525 .525));}}
X
f system/fvSchemes dictionary <<X
ddtSchemes {default $ddt;} gradSchemes {default Gauss linear;} laplacianSchemes {default Gauss linear corrected;} interpolationSchemes {default linear;} snGradSchemes {default corrected;}
divSchemes {default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear;}
X
f system/fvSolution dictionary <<X
solvers {p {solver PCG; preconditioner DIC; tolerance 1e-12; relTol .001;} pFinal {solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0;} U {solver PBiCGStab; preconditioner DILU; tolerance 1e-13; relTol .001;}}
SIMPLE {consistent yes; nNonOrthogonalCorrectors 0; residualControl {p 1e-9; U 1e-9;}} relaxationFactors {equations {U .9;}} PISO {nCorrectors 2; nNonOrthogonalCorrectors 0;}
X
f constant/transportProperties dictionary <<< "transportModel Newtonian; nu 1e-3;"
f constant/turbulenceProperties dictionary <<< "simulationType laminar;"
f 0/U volVectorField <<< "dimensions [0 1 -1 0 0 0 0]; internalField uniform (.01 0 0); boundaryField {inlet {type fixedValue; value uniform (.01 0 0);} outlet {type zeroGradient;} walls {type noSlip;}}"
f 0/p volScalarField <<< "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField {inlet {type zeroGradient;} outlet {type fixedValue; value uniform 0;} walls {type zeroGradient;}}"
blockMesh > mesh.log 2>&1; $s > run.log 2>&1
tail -n 1 postProcessing/drop/0/p | awk -v s=$s '{printf "%-11s pressure drop %.2f, difference from the exact 28.45: %+.1f %%\n", s, ($2-$3)/.4/1e-5, (($2-$3)/.4/1e-5/28.454-1)*100}'
cd ..; done
