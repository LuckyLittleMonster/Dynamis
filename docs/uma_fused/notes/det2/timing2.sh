#!/bin/bash
cd /mnt/home/hqin1/git/Dynamis-wt/det2
for r in c d; do
logs/det2/bench.sh t2k_off_$r 2k 0
logs/det2/bench.sh t2k_on_$r 2k 1
logs/det2/bench.sh t2k_det_$r 2k det
done
logs/det2/bench.sh t16k_det_a 16k det
