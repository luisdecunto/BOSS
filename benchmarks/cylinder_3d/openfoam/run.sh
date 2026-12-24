# bash run.sh FOLDER          simpleFoam with the repaired friction term (see lib/openfoam_repair)
source $BLOSS_LIB/openfoam_repair/build.sh
cd $1; blockMesh > mesh.log 2>&1 && checkMesh > check.log 2>&1; LD_PRELOAD=$REPAIR simpleFoam > run.log 2>&1
