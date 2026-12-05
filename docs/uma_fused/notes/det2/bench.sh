#!/bin/bash
# bench.sh <tag> <2k|16k> [rblock 0|1]  -> logs/det2/b/<tag>.{log,npz}  (dist_bench W=1, golden.sh settings)
source /mnt/home/hqin1/git/Dynamis-wt/det2/wt_env.sh
export DYNAMIS_DATA_DIR=/mnt/home/hqin1/data/uma_fused/ch4_mixed_eq
export DYNAMIS_DET2_STASH=0
export DYNAMIS_INDUCTOR_SCALE_RBLOCK=${3:-0}
if [ "${3:-0}" != "0" ]; then export DYNAMIS_COMPILE_CACHE_DIR=/mnt/home/hqin1/git/Dynamis-wt/det2/logs/det2/cache; else export DYNAMIS_COMPILE_CACHE_DIR=/mnt/home/hqin1/git/Dynamis-wt/det2/logs/det2/cache_v2; fi
mkdir -p logs/det2/b
PORT=$((29700 + RANDOM % 200))
echo "$(date -u +%T) bench start $1 $2 rblock=${3:-0}" >> logs/det2/runs.log
timeout 900 torchrun --nproc_per_node=1 --master_port=$PORT benchmarks/uma_fused/dist_bench.py --system ch4_$2_mixed \
  --fused --graph --exchanger default --iters 20 --warmup 3 --clean-exit --dump logs/det2/b/$1.npz > logs/det2/b/$1.log 2>&1
echo "exit $?" >> logs/det2/b/$1.log
echo "$(date -u +%T) bench end $1" >> logs/det2/runs.log
