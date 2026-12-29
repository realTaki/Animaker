"""Read only original source physical topology; no native poses or free trajectory."""
import sys,hashlib
import numpy as np
from constants import *
sys.path.insert(0,str(CANON/'base/qa'))
from posed_glb import PosedGLB
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_SHA
g=PosedGLB(SOURCE)
p=next(q for _,_,n,q in g.surfaces()if n==PANEL)
F=g.triangles(PANEL,p)[:2240];assert F.max()<N
np.save(ROOT/'private-frontF.npy',F)
