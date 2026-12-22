#!/bin/bash
# Direct simulation on several cores. bash dns.sh END CORES      needs a finished les_WALE as start
set -e; export TUTORIAL="$CONDA_PREFIX/tutorials/incompressible/pimpleFoam/LES/periodicPlaneChannel"; cd dns; blockMesh > mesh.log 2>&1
sed -i "s/^numberOfSubdomains .*/numberOfSubdomains $2;/; s/n           (1 2 2);/n           ($2 1 1);/" system/decomposeParDict; decomposePar > dec.log 2>&1
# The conda package starts with a dummy parallel library; the real one has to be loaded by hand.
mpirun -np $2 -genv LD_PRELOAD "$CONDA_PREFIX/lib/mpich-3.3/libPstream.so" pimpleFoam -parallel > run.log 2>&1; reconstructPar -latestTime > rec.log 2>&1
