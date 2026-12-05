#!/bin/bash
# usage: run1.sh <tag> [system] [extra env...]  -> logs/det2/r/<tag>.{log,npz}
source /mnt/home/hqin1/git/Dynamis-wt/det2/wt_env.sh
export DYNAMIS_DATA_DIR=${DATA:-/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq}
export DYNAMIS_COMPILE_CACHE_DIR=${CACHE:-/mnt/home/hqin1/git/Dynamis-wt/det2/logs/det2/cache}
mkdir -p logs/det2/r
SYS=${2:-ch4_2k_mixed}
echo "$(date -u +%T) start $1 $SYS DETALG=$DET2_DETALG BLAS=$DET2_BLAS CWC=$CUBLAS_WORKSPACE_CONFIG CACHE=$CACHE" >> logs/det2/runs.log
timeout 900 python benchmarks/uma_fused/det2/probe2.py --system $SYS --calls ${CALLS:-3} --out logs/det2/r/$1.npz > logs/det2/r/$1.log 2>&1
echo "exit $?" >> logs/det2/r/$1.log
echo "$(date -u +%T) end $1 $?" >> logs/det2/runs.log
