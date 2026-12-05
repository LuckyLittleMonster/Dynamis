#!/bin/bash
cd /mnt/home/hqin1/git/Dynamis-wt/det2
logs/det2/bench.sh t2k_off_a 2k 0
logs/det2/bench.sh t2k_on_a 2k 1
logs/det2/bench.sh t16k_off_a 16k 0
logs/det2/bench.sh t16k_on_a 16k 1
logs/det2/bench.sh t2k_off_b 2k 0
logs/det2/bench.sh t2k_on_b 2k 1
logs/det2/bench.sh t16k_off_b 16k 0
logs/det2/bench.sh t16k_on_b 16k 1
