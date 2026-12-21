"""Generate 2D records. The corresponding 3D reference is not generated here."""
from make import *
np.savez('inputs21.npz',**{k:np.array([capture(physical(200+c,3*N),tm,3) for c in range(48)]) for k,tm in [('tm3',True),('te3',False)]})
