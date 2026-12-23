#!/bin/bash
# Resolved large eddies in a channel, from the tutorial periodicPlaneChannel of OpenFOAM (60k cells). bash les.sh WALE|none [END_TIME]       none: no model for the small eddies
# The flow rate is that of the DNS (Re = bulk speed x half height / viscosity = 6882), so the friction at the wall is a result.
source $BOSS_LIB/openfoam_repair/build.sh          # repaired friction term
set -e; m=$1; d=les_$m; cp -r "$CONDA_PREFIX/tutorials/incompressible/pimpleFoam/LES/periodicPlaneChannel" $d; cd $d; mv 0.orig 0; gunzip 0/*.gz
sed -i 's/Ubar .*/Ubar (0.13764 0 0);/' constant/fvOptions; [ $m = none ] && sed -i 's/^simulationType .*/simulationType laminar;/' constant/turbulenceProperties
sed -i "s/^endTime .*/endTime ${2:-2000};/; s/^writeInterval .*/writeInterval 1000;/; s/        type            fieldAverage;/        type            fieldAverage; timeStart 400;/; s/^functions/functions { centres { type writeCellCentres; libs (fieldFunctionObjects); writeControl writeTime; } }\nfunctions/" system/controlDict
blockMesh > mesh.log 2>&1; LD_PRELOAD=$REPAIR pimpleFoam > run.log 2>&1
