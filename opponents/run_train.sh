#!/usr/bin/env bash
# Launch train_opp.py detached: nice 19, OMP/MKL 1; writes train/TAG.pid (setsid shell) and train/TAG.done (exit code).
# Red lines: local load <= 11.5, GPU mem used <= 9G before start; school load <= 10.5 (expected after start: +1).
# usage: run_train.sh OPP TAG [train_opp.py args...]
set -euo pipefail
cd "$(dirname "$0")"
opp=$1 tag=$2; shift 2
load=$(cut -d' ' -f1 /proc/loadavg)
if [[ $PWD == /path/to/work/* ]]; then PY=jasper_q1opp/bin/python ok=$(awk -v l=$load 'BEGIN{print (l+1<=10.5)}')
else PY=q1opp_local/bin/python gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  ok=$(awk -v l=$load -v g=$gpu 'BEGIN{print (l+1<=11.5 && g<=9216)}'); fi
echo "$(date '+%F %T') $tag load $load ${gpu:+gpu ${gpu}MiB}"
[[ $ok == 1 ]] || { echo 'red line, not started'; exit 3; }
mkdir -p train
[[ ! -e train/$tag.pid && ! -e train/$tag ]]
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore setsid nohup bash -c \
  "nice -n 19 $PY train_opp.py $opp train/$tag $* > train/$tag.stdout 2>&1; echo \$? > train/$tag.done" >/dev/null 2>&1 &
echo $! > train/$tag.pid
echo "started $tag pid $(cat train/$tag.pid)"
