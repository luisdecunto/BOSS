#!/bin/bash
# Flow over a step with one turbulence model, from the tutorial backwardFacingStep2D of OpenFOAM. bash step.sh MODEL [fine]      fine: twice the cells in each direction
set -e; m=$1; d=$m$2; cp -r "$CONDA_PREFIX/tutorials/incompressible/simpleFoam/backwardFacingStep2D" $d; cd $d; mv 0.orig 0
sed -i "s/RASModel        kOmegaSST;/RASModel        $m;/" constant/turbulenceProperties
sed -i 's/div(phi,k) /div(phi,nuTilda) $turbulence;\n    div(phi,k) /' system/fvSchemes; sed -i 's/(U|k|epsilon|omega)/(U|k|epsilon|omega|nuTilda)/; s/|omega|f|v2)/|omega|nuTilda|f|v2)/' system/fvSolution
sed -i 's/^endTime .*/endTime 4000;/; s/^writeInterval .*/writeInterval 500;/' system/controlDict
# The tutorial sets no turbulence at the inlet for Spalart-Allmaras, and the flow stays laminar. Usual choice: 3 times the viscosity at the inlet, 0 at the wall.
python3 - <<'PY'
import re
p = "0/nuTilda"; s = open(p).read(); s = s.replace("uniform 0;", "uniform 4.68e-5;", 1); s = re.sub(r'(\(upperWall\|lowerWall\)"\s*\{\s*type\s+)zeroGradient;', r"\1fixedValue; value uniform 0;", s); open(p, "w").write(s)
# The mesh resolves the wall layer. With the wall function of the tutorial, single cells get a huge wall viscosity and friction (spikes); so no wall function here.
s = open("0/nut").read(); s, k = re.subn(r'(\(upperWall\|lowerWall\)"\s*\{)[^}]*\}', r"\1 type fixedValue; value uniform 0; }", s); assert k == 1; open("0/nut", "w").write(s)
PY
if [ "$2" = fine ]; then python3 - <<'PY'
import re
p = "system/blockMeshDict"; s = open(p).read(); s = re.sub(r"\n    \((\d+) (\d+) 1\)", lambda k: f"\n    ({2*int(k[1])} {2*int(k[2])} 1)", s); open(p, "w").write(s)
PY
fi
blockMesh > mesh.log 2>&1; simpleFoam > run.log 2>&1
