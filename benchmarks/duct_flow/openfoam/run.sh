# bash run.sh          simpleFoam as delivered, simpleFoam with the repaired friction term, icoFoam (does not have that term)
source $BLOSS_LIB/openfoam_repair/build.sh
for d in delivered* repaired* ico; do (cd $d; blockMesh > mesh.log 2>&1; case $d in delivered*) simpleFoam;; repaired*) LD_PRELOAD=$REPAIR simpleFoam;; ico) icoFoam;; esac > run.log 2>&1); done
