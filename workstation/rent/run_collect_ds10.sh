#!/usr/bin/env bash
# QD-DL-77 / QD-DL-80 (29/11/2026): hrc-ds-1.0 collection on the laptop. Shard list lines `group task split seed [fault|variant-free]`,
# one seed per shard root (same layout as run_collect_laptop.sh), automatic gate (--gate), review video for the montage,
# all grades kept in the shard (pilot archive; build_train_set takes accepted only). A failed shard is retried once
# (29/11 trial: I3 video-encoder pool died, BrokenProcessPool). Pauses while MemAvailable < 3 GB or disk free < 3 GB.
#   P=1 bash workstation/rent/run_collect_ds10.sh LIST OUT_ROOT
set -uo pipefail
cd "$(dirname "$0")/../.."
LIST=$1; R=$2; mkdir -p "$R/logs"; PROG=$R/progress.txt; export R PROG
shard() {
  g=$1; t=$2; sp=$3; s0=$4; f=${5:-}; name="${g}_${t}_${sp}_${s0}${f:+_$f}"; root="$R/$name"
  [ -f "$root/DONE" ] && exit 0
  for try in 1 2; do
    while true; do
      avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); disk=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9)
      [ "$avail" -ge 3 ] && [ "$disk" -ge 3 ] && break; sleep 30
    done
    choom -n 500 -- ./run.sh -m tools.collect --group "$g" --tasks "$t" --split "$sp" --n-seeds 1 --first-seed "$s0" --root "$root" \
      --pilot-abc --gate --review-video ${f:+--fault-types $f} >> "$R/logs/$name.log" 2>&1
    rc=$?; echo "$(date '+%F %T') $name try $try exit $rc" >> "$PROG"
    [ $rc -eq 0 ] && { touch "$root/DONE"; break; }
  done
}
export -f shard
xargs -P "${P:-1}" -L 1 bash -c 'shard "$@"' _ < "$LIST"
echo "$(date '+%F %T') ALL_SHARDS_FINISHED" >> "$PROG"
