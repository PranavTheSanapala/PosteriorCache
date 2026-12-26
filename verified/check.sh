#!/bin/bash
# Checks the proofs. ANTT_HOME is the antt/ folder of https://github.com/anthropics/rattle, where
# `cargo build --release -p antt -p antt-core` has been run. Exit status 0 means that every proof holds.
set -euo pipefail

antt_home=$(realpath "${ANTT_HOME:?set it to the antt/ folder of a clone of anthropics/rattle}")
here=$(dirname "$(realpath "$0")")
project=$(mktemp -d)
trap 'rm -rf "$project"' EXIT

cp -r "$here/src" "$project/src"
sed "s|ANTT_HOME|$antt_home|g" "$here/antt-project.json" > "$project/antt-project.json"
cd "$project"
"$antt_home/target/release/antt" check --no-cache "$@" src
