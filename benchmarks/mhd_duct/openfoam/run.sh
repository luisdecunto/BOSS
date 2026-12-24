# bash run.sh JOBS      all cases with mhdFoam
ls -d shercliff_* hunt_* | OMP_NUM_THREADS=1 xargs -P ${1:-4} -I{} bash -c 'cd {}; blockMesh > mesh.log 2>&1; mhdFoam > run.log 2>&1; echo ClockTime = $SECONDS >> run.log'
