# all short bars (23.47 mm), 3 at a time; a shot is stopped after 300 s
grep -v "^#\|^material" "$BLOSS_DATA/impact.csv" | awk -F, '$2=="23.47" {print $1,$3}' | xargs -P ${JOBS:-3} -L 1 bash -c 'FRAMES=1 timeout 300 python impact.py 6 23.47 $0 $1 > log_$0_$1.txt 2>&1'
