#!/bin/bash
# component profiles for NOTES_PROFILE.md (sequential, GPU 0)
source /mnt/home/hqin1/git/Dynamis-wt/int2/wt_env.sh
export DYNAMIS_DATA_DIR=/mnt/home/hqin1/git/Dynamis/experiments/exp_datasets/baselines
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
for spec in "${@}"; do
  set -- $spec   # system path [--no-tf32]
  tag=prof_$2_${1#ch4_}${3:+_fp32}; tag=${tag%_splited*}${3:+_fp32}
  echo "=== $(date -u +%T) $spec -> logs/$tag.log"
  timeout 1500 python benchmarks/uma_fused/profile_e2e_components.py --system $1 --path $2 $3 --json logs/$tag.json > logs/$tag.log 2>&1
  echo "exit $? $(date -u +%T)"
  grep -E "ms/predict|GPU busy" logs/$tag.log
done
