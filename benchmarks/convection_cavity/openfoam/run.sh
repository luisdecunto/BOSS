# bash run.sh          every flow, two at a time
one() { cd $1 && blockMesh > mesh.log 2>&1 && buoyantBoussinesqSimpleFoam > run.log 2>&1; }; export -f one
ls -d ra* | xargs -P 2 -I{} bash -c "one {}"
