# bash run.sh CELLS [PROCESSORS]
cd r$1 && blockMesh > mesh.log 2>&1 && if [ ${2:-1} = 1 ]; then rhoCentralFoam > run.log 2>&1; else
  echo "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; } numberOfSubdomains $2; method scotch;" > system/decomposeParDict; decomposePar > dec.log 2>&1 && mpirun -np $2 -genv LD_PRELOAD "$CONDA_PREFIX/lib/mpich-3.3/libPstream.so" rhoCentralFoam -parallel > run.log 2>&1 && reconstructPar -time 0.8 > rec.log 2>&1; fi; tail -3 run.log | head -1
