"""Verification-only coupled Ar solves. No prediction data, continuation or fitting.

Run from arstudy/base with source env.sh first, e.g.
  python refs.py --grid H --b .45 --ids 0:16 --currents 7,8.5,10,13,17 --out ../refs --workers 4
  python refs.py --grid M --b .45 --jobs pairs.csv --out ../refs --workers 4
CSV columns g,I. Separate directory per law, tolerance or layout revision.
A job solves both ring positions, with independent starts. Fields x[p,0:3] are
P,n,T as in validate.py. s is public.sectors(P); U is the sum of 4s populations.
cpu includes worker setup, both solves, diagnostics and compressed data write.
The total CPU in run_*.json also includes parent, imports and worker overhead.
"""
import os
import time
from time import process_time as clock
import argparse
import csv
from io import BytesIO
import json
import multiprocessing as mp
from pathlib import Path
import resource
import traceback
from zipfile import ZipFile

for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'

import numpy as np
from scipy.constants import mu_0 as mu, pi
from scipy.special import jv
from layouts import cases, turns
from public import sectors, amps
from measure import m


def source(em, g, d):
    """Assemble the actual turn groups, including passive mutual inductance."""
    a, M0, ring, h0 = em._circuit(d)
    k = em.k
    M = h = 0.
    groups = turns(g)
    for radii, dis, zc, deg in groups:
        z, dr, phi = zc/1000., dis/1000., np.deg2rad(deg)
        dist = abs(d.dr*np.exp(1j*d.phi) - dr*np.exp(1j*phi))
        geom = jv(1,k*d.ar)*jv(0,k*dist)*np.exp(-k*abs(d.zr-z))
        for r in np.asarray(radii)/1000.:
            h = h + em.loop(r, dr, z, phi)
            M += mu*pi*d.ar*em.dk*np.sum(geom*jv(1,k*r)*r)
    h = h.reshape(em.mesh.nz,em.nh,-1).transpose(1,0,2).astype(complex).ravel()
    if len(groups) == 1 and groups[0][-1] == 0 and tuple(groups[0][0]) == tuple(cases[g][0]):
        np.testing.assert_allclose(h, h0, rtol=1e-10, atol=1e-22)
        np.testing.assert_allclose(M, M0, rtol=1e-11)
    return a, M, ring, h


def solve(job):
    started = clock()
    dest, key, grid, g, I, law, tol, b = job
    if b is None:
        def loss(n):
            return m.hidden(law,n)
    else:
        import thermal
        def loss(n):
            return thermal.loss(n,b)
    em = m.getop(grid)
    setup = clock()-started
    fields, diagnostics, times = [], [], []
    for d in m.make(*cases[g]):
        start = clock()
        original = em._circuit
        failures = em.failures
        ext = source(em, g, d)
        em.last = None
        em._circuit = lambda _: ext
        try:
            x, info = m.forward(m.ks[law],loss,d,I,grid,tol)
        finally:
            em._circuit = original
            em.last = None
        if (em.failures != failures or not np.isfinite(info).all() or
                not np.isfinite(x).all() or max(info[1:6]) >= 1e-6 or
                info[7] >= 1e-7 or np.min(x[:2]) <= 0 or x[2].min() < 0):
            raise RuntimeError((grid,g,I,law,info,em.failures-failures))
        fields.append(x)
        diagnostics.append(info)
        times.append(clock()-start)
    info = np.stack(diagnostics)
    raw = np.stack(fields)
    if raw.shape[0] != 2 or raw.shape[-1] % 8:
        raise ValueError('Expected two ring positions and 8 equal azimuthal sectors.')
    x = raw[:,[2,0,1]]
    s = sectors(x[:,0])
    tmp = dest.with_suffix('.%d.tmp' % os.getpid())
    try:
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, x=x, s=s, info=info, U=raw[:,3],
                                g=g,I=I,grid=grid,law=law,b=np.nan if b is None else b,
                                k=m.ks[law],tol=tol,signature=key,
                                cpu_per_state=times,cpu_setup=setup)
        # Append timing after compressing all large arrays. Parent also logs total CPU.
        with ZipFile(tmp,'a') as z:
            buf = BytesIO()
            np.save(buf, clock()-started)
            z.writestr('cpu.npy',buf.getvalue())
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(g=g,I=I,grid=grid,cpu=clock()-started,setup=setup,
                max_residual=float(info[:,1:6].max()),max_power_error=float(info[:,7].max()))


def guarded(job):
    start = clock()
    try:
        return solve(job)
    except Exception:
        return dict(g=job[3],I=job[4],grid=job[2],cpu=clock()-start,error=traceback.format_exc())


def ids(spec):
    for token in spec.split(','):
        if ':' in token:
            yield from range(*map(int,token.split(':')))
        else:
            yield int(token)


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--grid',required=True,choices=sorted(m.grids))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ids',help='0:16 means 0,...,15. Also accepts comma lists.')
    group.add_argument('--jobs',type=Path,help='CSV columns g,I')
    parser.add_argument('--currents',default=','.join(map(str,amps)))
    thermo = parser.add_mutually_exclusive_group()
    thermo.add_argument('--law',default=5,type=int,choices=range(len(m.ks)),help='Original NL53 index')
    thermo.add_argument('--b',type=float,help='Use thermal.loss(n,b) with k=17')
    parser.add_argument('--tol',default=8e-9,type=float)
    parser.add_argument('--out',type=Path,default=Path('ref'))
    parser.add_argument('--workers',type=int,default=1)
    a = parser.parse_args()
    if a.b is not None:
        import thermal
        if m.ks[a.law] != 17 or not np.isfinite(a.b):
            parser.error('Invalid thermal case.')
        assert callable(thermal.loss)
    if a.workers < 1 or not 0 < a.tol < 1e-6:
        parser.error('Invalid workers or tolerance.')
    if a.jobs is not None:
        with a.jobs.open(encoding='utf-8-sig') as f:
            pairs = [(int(row['g']),float(row['I'])) for row in csv.DictReader(f)]
    else:
        pairs = [(g,float(I)) for I in a.currents.split(',') for g in ids(a.ids)]
    a.out.mkdir(exist_ok=True,parents=True)
    pending = []
    dests = set()
    for g,I in dict.fromkeys(pairs):
        if not (0 <= g < len(cases) and np.isfinite(I) and I > 0):
            parser.error('Invalid g or I: %s'%((g,I),))
        dest = a.out / ('%s_%02d_%.7f.npz'%(a.grid,g,I))
        if dest in dests:
            raise ValueError('I values collide at 7 decimals: %s'%dest)
        dests.add(dest)
        key = repr(('ArNL53_v1',g,I,a.grid,m.grids[a.grid],a.law,a.tol,cases[g],turns(g)))
        if a.b is not None:
            key += repr(('thermal.loss',a.b))
        if dest.exists():
            with np.load(dest,allow_pickle=False) as old:
                if 'signature' not in old or old['signature'].item()!=key:
                    raise ValueError('Configuration mismatch. Use another output directory: %s'%dest)
            continue
        pending.append((dest,key,a.grid,g,I,a.law,a.tol,a.b))
    nw = min(a.workers,len(pending))
    print(a.grid,'law',a.law,'b',a.b,'pending',len(pending),'skipped',len(dests)-len(pending),'workers',nw,flush=True)
    if not pending:
        return
    rows = []
    def consume(results):
        for row in results:
            rows.append(row)
            print(len(rows),len(pending),row['grid'],row['g'],row['I'],'cpu',round(row['cpu'],3),
                  row.get('error','ok'),flush=True)
    if nw == 1:
        consume(map(guarded,pending))
    else:
        with mp.get_context('fork').Pool(nw) as pool:
            consume(pool.imap_unordered(guarded,pending,chunksize=1))
            pool.close()
            pool.join()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    allcpu = clock()+usage.ru_utime+usage.ru_stime
    report = dict(grid=a.grid,law=a.law,b=a.b,tol=a.tol,workers=nw,skipped=len(dests)-len(pending),
                  total_cpu=allcpu,cpu_jobs=sum(r['cpu'] for r in rows),
                  elapsed_after_import=time.perf_counter()-start,results=rows)
    fn = a.out / ('run_%s_%d.json'%(a.grid,time.time_ns()))
    fn.write_text(json.dumps(report,indent=2)+'\n')
    print(fn,'total_cpu',round(allcpu,3),flush=True)
    if any('error' in r for r in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
