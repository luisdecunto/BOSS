# bash dns.sh FOLDER          direct simulation on two processors, with the repaired friction term (see lib/openfoam_repair)
source $BLOSS_LIB/openfoam_repair/build.sh
cd $1; blockMesh > mesh.log 2>&1; sed -i "s/^numberOfSubdomains .*/numberOfSubdomains 2;/; s/n           (1 2 2);/n           (2 1 1);/" system/decomposeParDict; decomposePar > dec.log 2>&1
mpirun -np 2 -genv LD_PRELOAD "$CONDA_PREFIX/lib/mpich-3.3/libPstream.so $REPAIR" pimpleFoam -parallel > run.log 2>&1; reconstructPar -latestTime > rec.log 2>&1
