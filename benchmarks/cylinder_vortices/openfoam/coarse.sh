# bash coarse.sh          the same flow with far too few cells, one processor, minutes. Shown at the start of the website (site/build.py pillar reads work/pillar)
# With 348 and 608 cells the stream behind the cylinder stays calm for ever: no whirls, no lift, no warning. Largest lift (published 0.99 to 1.01):
# 348: 0.00    608: 0.00    940: 0.02    1344: 0.51    2432: 0.79    3760: 0.86    7392: 0.91    21696: 0.96 (the benchmark)
# The whirls start slowly on coarse grids, so these runs go on until the lift no longer changes.
for q in "6 .004 25" "8 .004 25" "10 .003 25" "12 .003 21" "16 .002 15" "20 .002 13" "28 .002 10"; do
    set -- $q; python3 make.py $1 $2 linear_$1; sed -i "s/endTime 7;/endTime $3;/" linear_$1/system/controlDict
    (cd linear_$1 && blockMesh > mesh.log && checkMesh > check.log && pimpleFoam > run.log)
done
