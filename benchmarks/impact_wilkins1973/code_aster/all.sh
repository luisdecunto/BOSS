# all shots of the data file, 4 at a time; a shot is stopped after 280 s
grep -v "^#\|^material" "$BLOSS_DATA/impact.csv" | awk -F, '{print $1,$2,$3}' | xargs -P ${JOBS:-4} -L 1 bash -c 'MAT=$0 L0=$1 U=$2 N=5 timeout 280 run_aster impact.py > log_$0_$1_$2.txt 2>&1'
