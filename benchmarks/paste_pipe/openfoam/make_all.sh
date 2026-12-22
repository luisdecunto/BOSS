# bash make_all.sh CELLS          writes every case. Pipe: three liquids. Duct: rising yield stress; "thin": solid paste only 100 times as thick as the liquid
n=$1
for f in sauce paste gel; do python make.py pipe $f $n 1e4 pipe_$f; done
for y in 0 .1 .2 .3 .4 .45 .5 .55 .6; do python make.py duct $y $n 1e4 duct_$y; done
for y in .3 .55; do python make.py duct $y $n 1e2 thin_$y; done
