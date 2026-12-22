# bash run.sh CELLS RAYLEIGH ...     two at a time
n=$1; shift
one() { python3 make.py $1 $2 ra$1; cd ra$1; blockMesh > mesh.log 2>&1; buoyantBoussinesqSimpleFoam > run.log 2>&1; }
export -f one; printf "%s\n" "$@" | xargs -P 2 -I{} bash -c "one {} $n"; python3 -c "import numpy" 2> /dev/null && python3 read.py $n "$@"
