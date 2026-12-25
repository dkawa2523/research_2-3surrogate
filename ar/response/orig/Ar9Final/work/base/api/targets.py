from physics import *
def make(r,dx,z,ar,dr,zr,angles):
    return [Loops(tuple(.001*a for a in r),.001*dx,.001*z,.001*ar,.001*dr,.001*zr,np.deg2rad(phi)) for phi in angles]
coils=[
make((26,42,58,74),24,26,34,66,13,(6,152)),
make((32,50,68,86),33,31,40,79,16,(13,161)),
make((46,65,84),37,30,42,75,14,(3,143)),
make((39,59,78,96),45,35,49,80,17,(6,159)),
make((65,85,105),33,32,45,84,15,(9,152)),
make((80,98,116),24,29,41,90,15,(8,158)),
make((30,44,58,72),27,25,37,74,13,(78,161)),
make((40,57,74,91),41,33,45,77,16,(5,81)),
make((34,49,64,79),34,29,42,72,14,(20,145)),
make((47,66,85,104),36,34,41,83,18,(58,165)),
make((24,39,54,69),19,24,35,66,12,(8,155)),
make((49,68,87),41,32,48,87,16,(7,168))]
currents=[6.,10.,17.]
def reduce(m,P):
    # exact volume overlap with 8 fixed 45-degree sectors for nt multiple of 8
    w=np.clip(m.nz/3-np.arange(m.nz),0,1)/(m.nz/3)
    b=(w@P.reshape(m.nz,-1)).reshape(m.nr,m.nt)
    r=np.linspace(0,1,m.nr+1)
    y=np.diff(np.minimum(1,2*r)**2)@b
    return np.r_[y.reshape(8,-1).mean(1),np.diff(r*r)@b.mean(1)]
def contrast(V):
    return (200*(V[...,1,:,:8]-V[...,0,:,:8])/(V[...,1,:,8:]+V[...,0,:,8:])).swapaxes(-1,-2)
def label(d):return np.where((d[...,0]*d[...,-1]<0)&(np.minimum(abs(d[...,0]),abs(d[...,-1]))>=2),np.sign(d[...,0]),0)
def root(d):
    if d[0]*d[-1]>=0:return np.nan
    p=np.polyfit(1/np.array(currents),d,2)
    return 1/brentq(lambda u:np.polyval(p,u),1/17,1/6)
def roots(d):return np.apply_along_axis(root,-1,d)
