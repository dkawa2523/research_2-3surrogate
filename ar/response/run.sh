set -euo pipefail
source env.sh
mkdir -p models results
python classical.py > classical.log
python higher.py > high.log
python plans.py > fixed.log
python numerics.py >num.log
python learn.py 151 warm_goal warm_cubic pure_cubic warm_state warm_fixed >fit.log
python learn.py 151 pure_goal >pure.log
bash verify.sh
python audit.py > audit.log
python dispute.py >dispute.log
sha256sum dispute.py dispute.md dispute.csv prior.sha256 >extra.sha256
python dispute.py verify >extra.log
python dispute.py score >extra_scores.log
python tailfit.py >tail.log
bash finalize.sh
python posthoc.py >posthoc.log
python explain.py >explain.log
python diagram.py
python matched.py >match.log
python matchscore.py >matchscore.log
python controls.py >controls.log
python controlscore.py >controlscore.log
python physical.py >physical.log
sha256sum intervene.py physical.py results/driver.csv results/locations.csv new.sha256 >driver.sha256
python intervene.py >intervene.log
python field.py
