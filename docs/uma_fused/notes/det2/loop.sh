#!/bin/bash
# loop.sh <prefix> <n> [system]
for i in $(seq 1 $2); do /mnt/home/hqin1/git/Dynamis-wt/det2/logs/det2/run1.sh $1$i $3; done
