# bash all.sh GRAINS SEEDS      three shapes in the folder n<GRAINS>, JOBS at a time, one thread each
mkdir -p n$1; cp *.py n$1/; cd n$1
for a in 6 3 1; do for s in $2; do echo $a $s $1; done; done | OMP_NUM_THREADS=1 xargs -P ${JOBS:-3} -L 1 bash -c 'python column.py $0 $1 $2 > log_$0_$1 2>&1'
