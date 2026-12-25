#!/usr/bin/env bash
# Run each legacy entry point in its own process. engine() changes cwd.
set -euo pipefail
cd "$(dirname "$0")"
source arprinciple/env.sh
unset PYTHONPATH PYTHONOPTIMIZE
mode=${1:-check}
case "$mode" in
  check|diagnostics|baseline|evaluate) ;;
  *) echo "usage: bash run.sh [check|diagnostics|baseline|evaluate [workers]]" >&2; exit 2 ;;
esac
if [[ "$mode" == evaluate && ! "${2:-1}" =~ ^[1-9][0-9]*$ ]]; then
  echo "workers must be a positive integer" >&2; exit 2
fi

mkdir -p runs
work=$(mktemp -d "$PWD/runs/$mode.XXXXXXXX")
echo "Run directory: $work"
cp -R arprinciple "$work/"
if [[ "$mode" == baseline ]]; then
  # The unsupervised arm gets the public geometry and physics code only.
  mkdir "$work/physics"
  cp -R arprinciple/*.py arprinciple/geometry.npz arprinciple/orig "$work/physics/"
  (cd "$work/physics" && mkdir part && python -c "from subsets import run; run(('physics', 87), steps=6)")
  (cd "$work/arprinciple"
    python learn.py prepare
    python recover.py --prepare
    python recover.py
    python recover.py --flat
    python recover.py --template
    mkdir part
    python -c "from subsets import run; run(('part-recover', 87))")
elif [[ "$mode" == diagnostics ]]; then
  (cd "$work/arprinciple"
    python local_jacobian.py > ../local_jacobian.log
    python azimuth.py > ../azimuth.log
    python inverse.py > ../inverse.log)
else
  if [[ "$mode" == check ]]; then
    python verify.py hashes
  fi
  cp -R power sector "$work/"
  (cd "$work"
    if [[ "$mode" == evaluate ]]; then
      python sector/sector.py "${2:-1}" > sector.log
      python sector/wallonly.py > wallonly.log
      python power/control.py "${2:-1}" > power.log
    else
      python sector/sector.py read > sector.log
      python power/control.py > power.log
    fi
    python sector/pairs.py > pairs.log
    python power/control.py --forecast-only > forecast.log)
fi
python verify.py "$mode" "$work"
