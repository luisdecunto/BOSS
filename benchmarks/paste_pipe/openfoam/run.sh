# bash run.sh          every pipe and duct, two at a time
one() { cd $1 && blockMesh > mesh.log 2>&1 && pimpleFoam > run.log 2>&1; }; export -f one
ls -d pipe_* duct_* thin_* | xargs -P 2 -I{} bash -c 'one {}'
