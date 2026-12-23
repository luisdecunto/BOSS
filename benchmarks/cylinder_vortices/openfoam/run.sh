# bash run.sh FOLDER          on two processors
cd $1; blockMesh > mesh.log 2>&1 && checkMesh > check.log 2>&1; decomposePar > dec.log 2>&1
mpirun -np 2 -genv LD_PRELOAD "$CONDA_PREFIX/lib/mpich-3.3/libPstream.so" pimpleFoam -parallel > run.log 2>&1; reconstructPar -time "3:" > rec.log 2>&1; rm -rf processor*
