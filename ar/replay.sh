#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source base/env.sh
if test -f SHA256SUMS;then sha256sum --check --quiet SHA256SUMS;fi
cd base
python limits.py
python evaluate.py
python compare_all.py
python allocation.py
cd ..
python paths.py
python higher.py
python use.py --test
python charts.py
