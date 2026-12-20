"""Unseen shapes, sizes and heaters, never called by the encoder."""
from study import np,geo,eigh,ft,form_weights
from functools import lru_cache
def rect(i):
    w,d=[(1.7,1.21),(2.56,1.38),(2.06,2.23),(3.12,1.12)][i]
    l,x,y=geo(w,d,56,46)
    H=[.018+.93*np.exp(-85*(x-.72)**2-105*(y-.23)**2)+.56*np.exp(-37*(x-.23)**2-60*(y-.61)**2),
       .035+.8*((np.abs(y-.25-.47*x)<.08)&(x>.14)&(x<.83)),
       .02+.9*(((x-.53)**2+(y-.42)**2<.29**2)&((x-.53)**2+(y-.42)**2>.19**2))*(x+y>.71),
       .03+1.*((np.floor(x*7)+np.floor(y*4))%2==0)*(y>.2)*(x<.85)]
    return l,H[i]
def polygon(i):
    nx,ny=25,18
    x,y=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny,indexing='ij')
    masks=[~((x>.36)&(x<.73)&(y>.38)),((x-.34)**2+(y-.36)**2>.13**2)&((x-.72)**2+(y-.61)**2>.18**2),((x<.33)|(x>.67)|((y>.62)&(y<.81)))]
    mask=masks[i]
    source=[.03+1.*np.exp(-95*(x-.82)**2-80*(y-.72)**2),.02+1.*(abs(y+x-1.1)<.12),.02+1.*((x<.25)&(y<.45))+.35*((x>.8)&(y>.63))][i]
    ids=np.full(mask.shape,-1,dtype=int);ids[mask]=np.arange(mask.sum())
    A=np.zeros((mask.sum(),)*2)
    for ix,scale in [(0,nx/2.17),(1,ny/1.52)]:
        u=np.moveaxis(ids,ix,0)
        I,J=u[:-1],u[1:]; ok=(I>=0)&(J>=0)
        a,c=I[ok],J[ok]; A[a,c]=A[c,a]=-scale**2
    A[np.diag_indices(len(A))]=-A.sum(1)
    l,V=eigh(A);assert l[1]>.05
    l[0]=0
    return l,source[mask],V,mask
@lru_cache(None)
def targets():
    a=[]
    for i in range(4):
        l,h=rect(i);a.append((l.ravel(),ft(h).ravel(),form_weights(l)))
    for i in range(3):
        l,h,v,_=polygon(i);a.append((l,h@v,form_weights(l)))
    return a
