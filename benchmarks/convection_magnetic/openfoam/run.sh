# bash run.sh CELLS TIME_STEP JOBS          all three directions of the field, JOBS at a time
source build.sh; for f in ${FIELDS:-x y z}; do rm -rf field_$f; python make.py $f $1 $2 ${END:-60}; done
for f in ${FIELDS:-x y z}; do echo $f; done | OMP_NUM_THREADS=1 xargs -P ${3:-3} -I{} bash -c 'cd field_{}; blockMesh > mesh.log 2>&1; ../magConvection > run.log 2>&1'
