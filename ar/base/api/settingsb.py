"""Additional media and geometries, with angular order as sole change to X."""
from forecast49 import *
import edge49,refb,model49
assert len(media)==13
media.extend([(0,.472,.039,.32,31000.,1),(1,.542,.39,.21,135000.,0)])
drives=[
 ((25,41,57),22,32,43,82,15,(17,148)),
 ((32,49,66),36,28,45,88,13,(151,27)),
 ((40,58,76),43,26,42,85,12,(25,159)),
 ((28,46,64),27,35,46,79,17,(160,19))]
devices=[make(*t) for t in drives]
refb.geo=devices
assert refb.geo==devices
X=(22,15,40,7,6)
H=(22,15,40,7,14)
Q=(22,15,40,7,10)
sets=[13,14]
if __name__=='__main__':
    for k in sets:acquire(k)
