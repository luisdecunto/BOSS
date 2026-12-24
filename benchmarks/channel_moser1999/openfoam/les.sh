#!/bin/bash
# Resolved large eddies in a channel, from the tutorial periodicPlaneChannel of OpenFOAM (60k cells). bash les.sh WALE|none [END_TIME] [FINER]       none: no model for the small eddies; FINER 1.4: 1.4 times the cells in each direction, time steps 1.4 times shorter
# The flow rate is that of the DNS (Re = bulk speed x half height / viscosity = 6882), so the friction at the wall is a result.
source $BLOSS_LIB/openfoam_repair/build.sh          # repaired friction term
set -e; m=$1; d=les_$m; cp -r "$CONDA_PREFIX/tutorials/incompressible/pimpleFoam/LES/periodicPlaneChannel" $d; cd $d; mv 0.orig 0; gunzip 0/*.gz
sed -i 's/Ubar .*/Ubar (0.13764 0 0);/' constant/fvOptions; [ $m = none ] && sed -i 's/^simulationType .*/simulationType laminar;/' constant/turbulenceProperties
sed -i "s/^endTime .*/endTime ${2:-2000};/; s/^writeControl .*/writeControl runTime;/; s/^writeInterval .*/writeInterval 200;/; s/        type            fieldAverage;/        type            fieldAverage; timeStart 400;/; s/^functions/functions { centres { type writeCellCentres; libs (fieldFunctionObjects); writeControl writeTime; } }\nfunctions/" system/controlDict
f=${3:-1}; if [ $f != 1 ]; then          # the starting speeds come with the grid of the tutorial, so map them to the new grid
  cp -r . ../start_$m; (cd ../start_$m; blockMesh > mesh.log 2>&1); rm 0/*
  sed -i "s/(40 25 30)/($(awk "BEGIN {printf \"%d %d %d\", 40*$f+.5, 25*$f+.5, 30*$f+.5}"))/" system/blockMeshDict; sed -i "s/^deltaT .*/deltaT $(awk "BEGIN {printf \"%.16g\", .2/$f}");/" system/controlDict
fi
blockMesh > mesh.log 2>&1; if [ $f != 1 ]; then mapFields ../start_$m -consistent -sourceTime 0 > map.log 2>&1; fi
LD_PRELOAD=$REPAIR pimpleFoam > run.log 2>&1
