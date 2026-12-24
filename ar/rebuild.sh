#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d ./rerun.XXXXXXXX)
cp -r base inputs data raw *.py *.md replay.sh "$out"
cd "$out"
echo "Starting in $(pwd)"
source base/env.sh
mkdir -p scores task fig logs physics
jobs=${1:-3}
cd base
python operator_test.py "$jobs"
python guard.py "$jobs"
python path_test.py "$jobs" 0 22
python roots_test.py "$jobs"
python sparse.py "$jobs"
mkdir -p ../allocation
python allocation.py "$jobs"
cd ..
bash replay.sh
