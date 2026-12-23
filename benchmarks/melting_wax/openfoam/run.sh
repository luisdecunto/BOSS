# bash run.sh FOLDER
cd $1 && blockMesh > mesh.log 2>&1 && buoyantBoussinesqPimpleFoam > run.log 2>&1; tail -2 run.log
