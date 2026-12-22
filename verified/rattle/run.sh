#!/bin/bash
# Compiles the Rattle version of the cache and runs it on the recorded trace. Exit status 0 means that
# it agreed with Python after every step. It says nothing of proofs, since none is about this code.
#
# This uses Rattle's bootstrap compiler, which needs only AnTT and not the full `rattle` build.
# ANTT_HOME is the antt/ folder of a clone of https://github.com/anthropics/rattle, built with Cargo.
set -euo pipefail

antt_home=$(realpath "${ANTT_HOME:?set it to the antt/ folder of a clone of anthropics/rattle}")
rattle=$(realpath "$antt_home/../rattle")
here=$(dirname "$(realpath "$0")")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

cat > "$scratch/crates" <<END
core $rattle/library/core/src/lib.rt
block_cache $here/src/main.rt
END
export JOBS=${JOBS:-3} JOB_MEMORY=${JOB_MEMORY:-4} WORK=${WORK:-$scratch/work} ANTT=$antt_home/target/release/antt
"$rattle/reference/stage0/stage0.sh" --unproved "$scratch/crates" "$scratch/block_cache" 2> "$scratch/log" ||
  { cat "$scratch/log" >&2; exit 1; }

status=0
"$scratch/block_cache" || status=$?
[ $status = 0 ] && echo "The Rattle cache agrees with Python after every step." ||
  echo "error: the Rattle cache differs from Python (exit status $status; src/main.rt says at what)" >&2
exit $status
