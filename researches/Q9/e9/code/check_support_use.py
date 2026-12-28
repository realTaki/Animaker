import numpy as np,sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent
D=np.load(R/'source'/'hand-private.npz');P=D['local'];F=D['I'];reg=D['faceRegion'];B=BVHTree.FromPolygons(P.tolist(),F.tolist(),all_triangles=True)
PALM=np.array([[-.066,.0226,.0216,0,0],[-.045,.0214,.0194,0,0],[-.025,.0204,.0170,0,0],[-.008,.0200,.0154,0,0],[.006,.0208,.0146,.0004,-.0003],[.022,.0236,.0138,.0008,-.0006],[.040,.0262,.0124,.0006,-.0004]])
for x in [-.045,-.015,.006,.035]:
 hw,ht,cz,cy=[np.interp(x,PALM[:,0],PALM[:,k]) for k in range(1,5)];c=np.array([x,cy,cz]);v=[]
 for d,e in [([0,0,-1.],hw),([0,0,1.],hw),([0,-1.,0],ht),([0,1.,0],ht)]:
  q,n,i,d0=B.ray_cast(Vector(c),Vector(d),.06);ok=i is not None and e*.45<=d0<=e*1.65 and int(reg[i]) in ({0,5} if x<=.012 else {0})
  v.append((ok,None if i is None else int(reg[i]),d0))
 print('ACTUAL USED PALM AXIS',x,v)
