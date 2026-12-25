from induction import *
import hashlib,os
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
grids={'C':(10,6,16,4,3),'M':(14,9,24,5,4),'F':(18,12,32,6,5),'X':(22,15,40,7,6)}
# radii, fixed active eccentricity, passive radius, eccentricity, heights, two azimuths
designs=[
 ((.046,.067,.088),.038,.039,.085,.034,.016,0,180),
 ((.058,.080,.102),.029,.052,.078,.036,.017,45,135),
 ((.042,.059,.076),.047,.030,.094,.031,.016,0,90),
 ((.055,.077,.099),.034,.060,.070,.033,.015,0,135),
 ((.051,.070,.089),.041,.040,.072,.037,.019,45,180),
 ((.045,.065,.085),.042,.053,.082,.032,.015,90,180),
 ((.070,.091,.112),.020,.036,.098,.034,.016,45,135),
 ((.040,.061,.082),.050,.050,.071,.032,.016,0,180)]
pressures=[3.,6.]
amplitudes=[5.5,16.]
cases=[(i,j) for i in range(len(pressures)) for j in range(len(designs))]
def loop(j,k):
    r,dx,a,dr,zc,zr,*deg=designs[j]
    return Loops(r,dx,zc,a,dr,zr,np.deg2rad(deg[k]))
@lru_cache(3)
def solver(grid):
    g=grids[grid]
    return Vacuum(Mesh(*g[:3]),*g[3:])
def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def lock(file,files):Path(file).write_text(''.join(digest(name)+'  '+name+'\n' for name in files))
def check(file):
    for line in Path(file).read_text().splitlines():
        h,name=line.split()
        assert h==digest(name),name
