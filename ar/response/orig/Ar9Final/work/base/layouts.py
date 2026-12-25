"""Mirror configurations. Angles measured from the positive x axis."""
import numpy as np
cases=[];parameters=[]
def add(x,phi,b=45,l=75,h=15,delta=0.):
    parameters.append([x,phi,b,l,h,delta])
    cases.append(((31,48,65,82),x,31,b,l,h,(-phi+delta,phi+delta)))
for b,l,h in [(45,75,15),(49,59,12),(36,63,12),(43,85,19)]:
    for x in [0,12,26,36]:
        for phi in range(15,180,30):add(x,phi,b,l,h)
screen=len(cases)
def turns(g):
    r,d,h,*_=cases[g]
    return [(r,d,h,0.)]
from scipy.stats import qmc
fresh=screen
for u in qmc.LatinHypercube(6,seed=385101).random(32):
    x=8+30*u[0];phi=20+90*u[1];b=37+12*u[2];l=58+25*u[3];h=13+7*u[4];delta=20+138*u[5]
    add(*map(float,(x,phi,b,l,h,delta)))
fresh_end=len(cases)
mirrors=[26,10,86,69]
tilts={}
for g in [10,86,69]:
    for delta in [+2.,+4.,-4.]:
        tilts[len(cases)]=(g,delta)
        add(*parameters[g][:-1],delta)
