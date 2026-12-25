set -euo pipefail
source env.sh
python pick.py > pick.log
python frozen.py > freeze.log
sha256sum {base,classical,common,frozen,higher,learn,numerics,pick,plans,problem,score,truth}.py protocol.md env.sh nine.npz models/*.npz {axis,budget,candidates,fixed,intervention,picked,pred,selected}.csv $(find orig -type f -name '*.py' |sort) >prior.sha256
echo 'frozen'
python truth.py >truth.log 2>&1
python score.py >score.log 2>&1
echo 'verified'
