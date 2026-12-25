"""Reassemble four archived training histories. Standard library only."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
for line in (root / 'prior.sha256').read_text().splitlines():
    digest, name = line.split('  ', 1)
    target = root / name
    paths = sorted((root / 'parts').glob(target.name + '.*.bin'))
    if not paths:
        continue
    data = b''.join(part.read_bytes() for part in paths)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Invalid or missing parts for {name}')
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise FileExistsError(f'Keeping modified file {name}')
        continue
    with target.open('xb') as output:
        output.write(data)
    print(f'Restored {name}')
