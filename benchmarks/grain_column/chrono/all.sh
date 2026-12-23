# three shapes, JOBS at a time, one thread each; a column that was stopped goes on from its last state
for a in 6 3 1; do echo $a; done | OMP_NUM_THREADS=1 xargs -P ${JOBS:-3} -I{} bash -c 'python column.py {} 1 >> log_{} 2>&1'
