#!/usr/bin/env bash
# Run one stage on an SGX host, then check every case against its expected outcome. Results go to results/runs/ and results/raw/runs.log.
# Usage: scripts/run_stages.sh STAGE      STAGE: correct | qtrace | load | load24 | setup_eval | load_eval
#        scripts/run_stages.sh verify STAGE     reruns only the verdict of a finished stage
# Needs /dev/sgx_enclave and the builds (scripts/build.sh). The enclave runs in the huddle-sgx image (docker build -t huddle-sgx docker/)
# when that image exists. HD_HOST=1 runs it on the host instead, with the host's SGX SDK runtime, gcc and a python3 that has numpy;
# HD_HOST=0 insists on the image. On the host the app's /timing.lock is redirected to results/timing.lock (scripts/tlock.c).
# setup_eval and load_eval need STATE (native/make_states.py); load_eval also RATE (queries per second), NQ (queries) and WORKERS=1, 2, 4 or 7
# (2 and 4 run the load24 build: scripts/build.sh load24).
# TRACE_DIR (default results/runs) holds the qtrace trace files, each removed after its check.
set -uo pipefail
STAGES="correct qtrace load load24 setup_eval load_eval"
usage(){ echo "usage: $0 correct|qtrace|load|load24|setup_eval|load_eval|verify STAGE" >&2; exit 2; }
case "${1:-}" in
  verify) case " $STAGES " in *" ${2:-} "*) ;; *) usage ;; esac ;;
  "") usage ;;
  *) case " $STAGES " in *" $1 "*) ;; *) usage ;; esac ;;
esac
# STATE is resolved to an absolute path here, before the script changes into results/
if [ -n "${STATE:-}" ]; then SD=$(cd "$(dirname "$STATE")" 2>/dev/null && pwd) || { echo "STATE: no folder $(dirname "$STATE")" >&2; exit 2; }; STATE=$SD/$(basename "$STATE"); fi
A=$(cd "$(dirname "$0")/.." && pwd); SM=$A/fixtures/small; QS=$A/fixtures/query; O=$A/results/runs; mkdir -p $O $A/results/raw
cd $A/results; : > timing.lock; L=$A/results/raw/runs.log
TD=${TRACE_DIR:-$O}; mkdir -p "$TD" && TD=$(cd "$TD" && pwd) || { echo "TRACE_DIR: cannot use ${TRACE_DIR:-}" >&2; exit 2; }
if [ "${HD_HOST:-}" = 1 ] || { [ "${HD_HOST:-}" != 0 ] && ! docker image inspect huddle-sgx > /dev/null 2>&1; }; then MODE=host; else MODE=docker; fi
DV=(); if [ -n "${SD:-}" ]; then case "$SD/" in "$A"/*) ;; *) DV+=(-v "$SD:$SD:ro") ;; esac; fi   # a STATE outside this folder is mounted read-only
case "$TD/" in "$A"/*) ;; *) DV+=(-v "$TD:$TD") ;; esac
if [ "${1:-}" != verify ] && [ $MODE = host ] && [ ! -f $A/results/tlock.so ]; then
  gcc -shared -fPIC -O2 -o $A/results/tlock.so $A/scripts/tlock.c -ldl || { echo "cannot build results/tlock.so" >&2; exit 2; }; fi
drop(){ [ -f $L ] || return 0; grep -vE -- "$1" $L > $L.tmp; mv $L.tmp $L; }   # a stage starts its log lines clean
summ(){ grep -E '\[FATAL\]|^FATAL |^Z_GATE|^Z_PASS|^Z_AFTER|^Z_DONE|^SETUP_DONE|^SETUP [0-9]|^RPAY|^SNAPSHOT|^VERIFY|^DEPLOY_CHECK|^DEPLOY_DONE|^LANE_CHECK|^PAY_CHECK|^TT_REF' "$1" | tr '\n' ' '; }
treeof(){ case $1 in eq) echo enclave_qtrace ;; load|load_pad) echo enclave_load ;; load24) echo enclave_load24 ;; *) echo enclave ;; esac; }
sgx(){ # sgx VAR=value ... -- command args: the command runs in the image or on the host, from enclave/, with those variables
  local ev=() d=() e; while [ "$1" != -- ]; do ev+=("$1"); shift; done; shift
  if [ $MODE = docker ]; then for e in ${ev[@]+"${ev[@]}"}; do d+=(-e "$e"); done
    docker run --rm --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/sgx_enclave 2>/dev/null)" --device /dev/sgx_enclave -v "$A:$A" ${DV[@]+"${DV[@]}"} \
      -v "$A/results/timing.lock:/timing.lock" -v "$A/${WD:-enclave}:/work" -w /work ${d[@]+"${d[@]}"} huddle-sgx "$@"
  else ( cd $A/${WD:-enclave} && exec env ${ev[@]+"${ev[@]}"} TLOCK=$A/results/timing.lock LD_PRELOAD=$A/results/tlock.so nice -n 19 "$@" ); fi; }
py(){ # py -- script args: a checker, with checks/ on the path
  shift
  if [ $MODE = docker ]; then
    docker run --rm --user "$(id -u):$(id -g)" -v "$A:$A" ${DV[@]+"${DV[@]}"} -e PYTHONPATH=$A/checks -e H3_DIR=$A/checks huddle-sgx python3 "$@"
  else env PYTHONPATH=$A/checks H3_DIR=$A/checks nice -n 19 python3 "$@"; fi; }
run(){ # run NAME BUILD S N D STATE QPER SEED [VAR=value ...]
  local nm=$1 b=$2 S=$3 n=$4 D=$5 st=$6 qp=$7 sd=$8; shift 8; local o=$O/$nm t0=$(date +%s) rc=0 t; t=$A/$(treeof $b); WD=; case $b in load|load_pad|load24) WD=$(treeof $b) ;; esac
  [ -e $o.err ] && grep -q "^RUN $nm " $L 2>/dev/null && return 0          # restartable: a finished case is not repeated
  drop "^RUN $nm "
  sgx H3G_QB=20 "$@" -- timeout ${ZT:-3600} $t/build/$b/app $t/build/$b/enclave.signed.so h3f $S $n $D 1 $st $o $qp $sd ${TRACE_OUT:-} > $o.out 2> $o.err || rc=$?
  echo $rc > $o.rc
  echo "RUN $nm build=$b S=$S n=$n D=$D rc=$rc secs=$(( $(date +%s)-t0 )) $(summ $o.err)" >> $L; }
verdict(){ case $1 in
  correct|qtrace) python3 $A/checks/check_e.py $L $1 ;;
  setup_eval) python3 $A/checks/check_e.py $L setup ;;
  load) python3 $A/scripts/summarize_load.py --check $O/ld_cohort_1 $O/ld_cohort_7 $O/ld_lockstep_1 $O/ld_pad_1 ;;
  load24) python3 $A/scripts/summarize_load.py --check $O/ld_cohort_2 $O/ld_cohort_4 ;;
  load_eval) python3 $A/scripts/summarize_load.py --check $O/le_${WORKERS:-1} ;;
  *) usage ;; esac; }
ST=${1:-}   # the loop below resets $1 with set --
case $ST in
verify)     # rerun only the verdict of a finished stage on results/
  verdict $2; exit $? ;;
correct)    # deletes and list deletes at one and seven workers with full replay, 3 reads per epoch and the reference check; the deployed build's run
  for r in deletes l_deletes; do run e_${r}_1 e 1 1200000 19 $SM/$r.state 3 777 H3T_REF=40 H3E_RREF=20; run e_${r}_7 e 7 1200000 17 $SM/$r.state 3 777 H3T_REF=40 H3E_RREF=20; done
  run ed_deploy_1 ed 1 1200000 19 $SM/deploy_a100_uniform.state 3 777 H3U_DEPLOY=1
  run ed_deploy_7 ed 7 1200000 17 $SM/deploy_a100_uniform.state 3 777 H3U_DEPLOY=1 ;;
qtrace)     # whole-read traces: every entity queried at the last epoch's start, under the cohort and the lockstep rule
  drop '^QCHECK '
  q1(){ local b=$1 rule=$2 S=$3 rr=$4 thr=$5 D o chk qrc; shift 5; D=$([ $S = 1 ] && echo 19 || echo 17); o=q_${b}_${rule}_${S}_${rr}_${thr}
    rm -f "${O:?}/$o.err"      # the trace is removed after its check, so the case always runs again
    TRACE_OUT=$TD/$o.bin run $o $b $S 1200000 $D $QS/$rule.state 1 777 QALL=1 H3T_RR=$rr H3T_THR=$thr
    chk=$([ $S = 1 ] && echo check_trace_query_e.py || echo check_trace_query7_e.py)
    py -- $A/checks/$chk $TD/$o.bin $O/$o.cases $QS/$rule.json 266 10 $rr $thr "$@" > $O/$o.check 2>&1; qrc=$?
    echo "QCHECK $o rc=$qrc $(grep -h 'RESULT' $O/$o.check | tr '\n' ' ')" >> $L
    rm -f "${TD:?}/$o.bin"; }
  for rule in cohort lockstep; do q1 eq $rule 1 50 94; q1 eq $rule 1 8 16 --need-forms; q1 eq $rule 7 8 131; q1 eq $rule 7 2 16 --need-forms; done ;;
load)       # the open-loop load driver at one and seven workers under the cohort rule and at one under the lockstep rule, and the padded read
  for c in "cohort 1 19" "cohort 7 17" "lockstep 1 19"; do set -- $c
    run ld_$1_$2 load $2 1200000 $3 $QS/$1.state 0 777 LOAD_RATE=2 LOAD_M=1 LOAD_NQ=200 LOAD_SEED=11; done
  run ld_pad_1 load_pad 1 1200000 19 $SM/deletes.state 0 777 PAD_CELLS=20 PAD_REP=2 ;;
load24)     # the same driver under the cohort rule at two and four workers (build load24)
  for c in "2 18" "4 17"; do set -- $c
    run ld_cohort_$1 load24 $1 1200000 $2 $QS/cohort.state 0 777 LOAD_RATE=2 LOAD_M=1 LOAD_NQ=200 LOAD_SEED=11; done ;;
setup_eval) # the evaluated stores' setup with the pass; needs STATE and about 75 GB of memory; about 2 h at one worker
  : "${STATE:?set STATE to the .state file of the evaluated store}"
  ZT=14400 run e_setup_1 e 1 29500000 23 $STATE 0 20261107 H3Z_SETUP_ONLY=1
  ZT=14400 run e_setup_7 e 7 32200000 20 $STATE 0 20261107 H3Z_SETUP_ONLY=1 ;;
load_eval)  # the driver on an evaluated store; needs STATE, RATE, NQ and about 75 GB of memory (WORKERS=7: 62 GB)
  : "${STATE:?set STATE to the .state file of the evaluated store}" "${RATE:?set RATE, queries per second}" "${NQ:?set NQ, queries scheduled}"
  W=${WORKERS:-1}; b=load; case $W in 1) n=29700000; D=23 ;; 2) n=32700000; D=22; b=load24 ;; 4) n=32700000; D=21; b=load24 ;;
    7) n=32700000; D=20 ;; *) echo "WORKERS must be 1, 2, 4 or 7" >&2; exit 2 ;; esac
  ZT=${ZT:-86400} run le_$W $b $W $n $D $STATE 0 20261114 LOAD_RATE=$RATE LOAD_M=${LOAD_M:-1} LOAD_NQ=$NQ LOAD_SEED=20261114 ;;
*) usage ;;
esac
verdict $ST
