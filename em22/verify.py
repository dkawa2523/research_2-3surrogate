from pathlib import Path
import hashlib
import pandas as pd
base=Path(__file__).resolve().parent
files=list(base.glob('*/*.sha'))
assert len(files)==7
for path in sorted(files):
    for line in path.read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest()==digest,name
    print(path.name,'OK')
def read(file):return pd.read_csv(base/file)
r=read('run/roi_results.csv')
assert len(r)==300 and (r.pred==r.meas).all()
assert len(read('run/pred22.csv'))==9472
assert len(read('run/audit_score.csv'))==2496
assert len(read('flow3/out.csv'))==42
assert len(read('fluid/out.csv').drop_duplicates(['n','nt','profile','v','shape','eta']))==322
print('Counts and classifications OK')
