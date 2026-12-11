#!/bin/bash
# ctl.sh start RUN HOURS [extra args] | stop RUN | status RUN
[ -n "$TAKEHOME" ] && [ -d "$TAKEHOME" ] && export TAKEHOME="$(cd "$TAKEHOME" && pwd)"
cd "$(dirname "$0")"
usage() { echo "usage: ctl.sh start RUN HOURS [extra args] | stop RUN | status RUN" >&2; exit 2; }
[ -n "$2" ] || usage
case "$1" in
  start) [ -n "$3" ] || usage; mkdir -p runs; rm -f runs/$2/STOP; nohup setsid python3 evolve.py "$2" --hours "$3" "${@:4}" >> runs/$2.log 2>&1 & echo $! > runs/$2.pid; echo "started $(cat runs/$2.pid)";;
  stop)  [ -f runs/$2.pid ] && kill $(cat runs/$2.pid) 2>/dev/null; rm -f runs/$2.pid; echo stopped;;
  status) [ -f runs/$2.pid ] && kill -0 $(cat runs/$2.pid) 2>/dev/null && echo running || echo "not running";;
  *) usage;;
esac
