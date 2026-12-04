#!/usr/bin/env bash
# Build the enclave and its host application into <tree>/build/<name>/ (app, enclave.signed.so).
# Run inside the image (docker/Dockerfile) or on a host with the SGX SDK at $SGX_SDK.
# Usage: scripts/build.sh [name ...]      default: every build below. Each build takes a few minutes.
# enclave/ holds the source of the design in the paper. It ranks the candidates of the unsorted region on their full vectors, and
# the paper's timed reads ranked them by code score. enclave_qtrace/ adds the trace markers of the whole-read check
# (scripts/qtrace.patch) and enclave_load/ the open-loop load driver and the padded-read switch (scripts/load.patch). Both copies
# are made on first use, and every addition compiles only under its own flag. enclave_load24/ is enclave_load/ that also admits two
# and four workers (scripts/workers_2_4.py), with room for the larger trees that two and four workers set up.
set -euo pipefail
A=$(cd "$(dirname "$0")/.." && pwd); cd "$A"
: "${SGX_SDK:=/opt/intel/sgxsdk}"; set +u; source "$SGX_SDK/environment"; set -u
BASE="-DFIX_IV -DFIX_FRESHNESS -DFIX_BATCH -DH3B -DVER_POOL=17400000u -DEVAL_K=10 -DRL=10 -DH3F"
declare -A V=(
  [ed]=""                                 # the deployed build, without the test hooks
  [e]="-DF_TEST"                          # the same store with the test hooks the checks read
  [eq]="-DF_TEST -DH3B_TRACE"             # whole-read trace build (enclave_qtrace/)
  [load]="-DF_TEST"                       # the flags of e with the load driver (enclave_load/)
  [load_pad]="-DF_TEST -DT_WOVR_ALL=4096u"   # every read padded to width 4096: cost only, answers meaningless (enclave_load/)
  [load24]="-DF_TEST"                     # load with two and four workers admitted (enclave_load24/); not in the default list
)
declare -A TREE=( [eq]=enclave_qtrace [load]=enclave_load [load_pad]=enclave_load [load24]=enclave_load24 )
prep(){ # prep TREE PATCH: the variant tree is a copy of enclave/ with the patch applied, made once
  [ -d "$A/$1" ] && return 0
  command -v patch > /dev/null || { echo "patch is not installed"; exit 1; }
  mkdir -p "$A/$1"; ( cd "$A/enclave" && tar cf - --exclude=./build . ) | ( cd "$A/$1" && tar xf - )
  patch -s -p1 -d "$A/$1" < "$A/scripts/$2.patch" || { rm -rf "$A/$1"; echo "$2.patch does not apply"; exit 1; }
  [ "${3:-}" = s24 ] && { python3 "$A/scripts/workers_2_4.py" "$A/$1" || { rm -rf "$A/$1"; exit 1; }; }
  return 0
}
names=("$@"); [ ${#names[@]} -gt 0 ] || names=(ed e eq load load_pad)
for n in "${names[@]}"; do
  [ -n "${V[$n]+x}" ] || { echo "unknown build $n"; exit 2; }
  t=${TREE[$n]:-enclave}
  case $t in enclave_qtrace) prep $t qtrace ;; enclave_load) prep $t load ;; enclave_load24) prep $t load s24 ;; esac
  F="$BASE"; [ $n = load24 ] && F="${BASE/-DVER_POOL=17400000u/-DVER_POOL=17600000u}"
  mkdir -p "$A/$t/build"
  ( cd "$A/$t" && make all NAME=$n ABL="$F ${V[$n]}" -j"${HD_J:-$(nproc)}" > build/$n.log 2>&1 ) || { tail -30 "$A/$t/build/$n.log"; exit 1; }
  echo "built $n $(md5sum < "$A/$t/build/$n/enclave.signed.so" | cut -c1-32)"
done
