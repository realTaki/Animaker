"""Geometric gates in addition to manifold connectivity.
Strict interior crossings (ignores shared edges, tangency and coplanar contact)
and disagreement with area-weighted smooth normals. Units are caller-defined.
"""
import numpy as np
from base.qa.strict_crossing_gate import exact
def audit(vertices,triangles,regions=None):
 v=np.asarray(vertices,float);f=np.asarray(triangles,int);p=v[f];e=p[:,1]-p[:,0];g=p[:,2]-p[:,0];n=np.cross(e,g)
 unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
 avg=np.zeros_like(v)
 for k in range(3):np.add.at(avg,f[:,k],n)
 dots=(unit(n)*unit(unit(avg)[f].sum(1))).sum(1)
 ids=np.arange(len(f)) if regions is None else np.asarray(regions,int)
 chosen=np.zeros(len(f),bool);chosen[ids]=True
 xs=exact(v,f,chosen).tolist()
 return {'normalReversals':int((dots[ids]<0).sum()),'zeroArea':int((np.linalg.norm(n[ids],axis=1)<1e-15).sum()),'minNormalDot':float(dots[ids].min()),'strictCrossings':len(xs),'examples':xs[:8]}
