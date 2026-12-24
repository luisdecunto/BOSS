# bash run.sh DIRECTION CELLS TIME_STEP END PROCESSORS          one direction of the magnetic field
[ -x magConvection ] || source build.sh; rm -rf field_$1; python make.py $1 $2 $3 $4 $5; cd field_$1; blockMesh > mesh.log 2>&1
if [ $5 = 1 ]; then ../magConvection > run.log 2>&1; else decomposePar > dec.log 2>&1; mpirun -np $5 ../magConvection -parallel > run.log 2>&1 && reconstructPar -latestTime > rec.log 2>&1; fi
grep -q "^End" run.log
