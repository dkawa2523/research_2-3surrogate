set -euo pipefail
source env.sh
python fresh.py
sha256sum holdout.md tailfit.py fresh.py newpred.csv neweq.csv models/tail*.npz prior.sha256 >new.sha256
python fresh.py verify >verifynew.log 2>&1
python fresh.py score >fresh.log 2>&1
