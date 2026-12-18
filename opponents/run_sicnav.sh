#!/bin/bash
# SICNav 6x100 (criteria.md 预登记): 3 shards x 2 scenes, cases 20000:20100, school machine.
# Start gate per shard: load+1 <= 10.5, MemAvailable - 6.3G >= 6G; shards 15 s apart. Writes eval/sicnav_6x100/<shard>.{pid,done,log}.
cd "$(dirname "$0")"
D=eval/sicnav_6x100; mkdir -p $D
SH=(y05_v15,y05_vmix y0_v15,y1_v15 y05_v0518,y05_v05)
for i in 0 1 2; do
  load=$(cut -d' ' -f1 /proc/loadavg); mem=$(awk '/MemAvailable/{print $2/1048576}' /proc/meminfo)
  ok=$(awk -v l=$load -v m=$mem 'BEGIN{print (l+1<=10.5 && m-6.3>=6)}')
  echo "$(date '+%F %T') shard$i ${SH[$i]} load $load memavail ${mem}G ok=$ok"
  [ "$ok" = 1 ] || { echo "gate failed, stop"; exit 1; }
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 setsid nohup bash -c "nice -n 19 jasper_q1opp/bin/python eval_opp.py sicnav $D/shard$i --cases 20000:20100 --scenes ${SH[$i]} > $D/shard$i.log 2>&1; echo \$? > $D/shard$i.done" >/dev/null 2>&1 &
  echo $! > $D/shard$i.pid
  [ $i -lt 2 ] && sleep 15
done
