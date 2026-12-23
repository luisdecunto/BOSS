# three shapes, two seeds, JOBS at a time, one thread each
for a in 6 3 1; do for s in 1 2; do echo $a $s; done; done | OMP_NUM_THREADS=1 xargs -P ${JOBS:-3} -L 1 bash -c 'python column.py $0 $1 > log_$0_$1 2>&1'
