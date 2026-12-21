from transfer import *
a=pd.read_csv('out.csv')
d=a.query('n==47 and refine==1')
keys=['local','whole','pressure','azavg','half','half_ratio','velocity_error','flow_error']
q=d.groupby(['shape','eta'])[keys].mean()
s=np.log2(q.xs(1/64,level=1)/q.xs(1/128,level=1));s=s.mask(q.xs(1/128,level=1)<2e-13)
print('Slopes between 1/128 and 1/64');print(s.round(4).to_string())
pure=['m1','m2','m4','m8','sin1']
p=d[d['shape'].isin(pure)]
print('Bounds',len(p),(p.Q<p.bound_lo).sum(),(p.Q>p.bound_hi).sum(),p.whole.min(),p.query('shape!="m1"').half_ratio.max())
print('Simple modes only, percent'); print((p.groupby('eta')[keys].mean()*100).round(7).to_string())
print('4x finer sample source');print((a.query('n==47 and refine==4 and shape in @pure').groupby('eta')[['velocity_error','flow_error','datum']].mean()*100).round(6))
print('Q2/Q0');print(p.query('eta==.25 and shape!="sin1"').assign(r=lambda g:g.q2/g.q0).groupby('shape').r.mean())
print('convergence');print(a.query('v==1 and profile==0 and eta==.25 and shape in ["m1","m4"] and refine==1')[['n','shape','local','whole','half','velocity_error','flow_error','q2']])
print('Cubic term: mixed mode upper/lower signed')
u=d.query('shape=="mix"')
print((u.Q<u.q0+u.eta**2*u.q2).sum(),len(u))
print('Gap from indistinguishable worlds (one axisymmetric record)')
fields=[]
for (_,family) in p.groupby(['profile','eta','shape']):
    t,h=family.sort_values('v').itertuples(index=False)
    fields.append(dict(eta=t.eta,gap=abs(h.Q-t.Q)/(h.Q+t.Q)))
print(pd.DataFrame(fields).groupby('eta').gap.mean()*100)
