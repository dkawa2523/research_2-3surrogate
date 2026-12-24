"""Optional second validation process. Identical cases to confirm9, in reverse order."""
from confirm9 import *
if __name__=='__main__':
    begin()
    for j in range(len(pts)-1,-1,-1):
        i,h,P,a,D,S=pts[j]
        point(f'c{j:02d}','M',i,(h,P,a,D),S)
