# bash run.sh CELLS
cd r$1 && blockMesh > mesh.log 2>&1 && rhoCentralFoam > run.log 2>&1; tail -3 run.log | head -1
