"""Deterministic real native mesh orthographic mask measurement, no source asset loader."""
import cv2,numpy as np
def frame(cam):
 if 'toward'in cam:return tuple(np.array(cam[k],float)for k in ('toward','right','up'))
 yaw=np.radians(cam['yaw']);pitch=np.radians(cam['pitch']);tow=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)]);r=np.array([np.cos(yaw),0,-np.sin(yaw)]);up=np.cross(tow,r);return tow,r,up
def project(P,c,cam):
 S=c['raster']['resolution'];sc=S/c['raster']['spanM'];q=P-np.array(c['raster']['target']);_,r,u=frame(cam)
 return np.stack([S/2+q@r*sc,S/2-q@u*sc],axis=1)
def mask(P,F,c,cam):
 S=c['raster']['resolution'];xy=project(P,c,cam);v=np.round(xy*256).astype(np.int32);im=np.zeros((S,S),np.uint8)
 for t in v[F]:cv2.fillConvexPoly(im,t,1,lineType=cv2.LINE_8,shift=8)
 return im.astype(bool)
def border(m):return bool(np.any(m[[0,-1],:])or np.any(m[:,[0,-1]]))
def sections(m,c,cam):
 S=c['raster']['resolution'];sc=S/c['raster']['spanM'];_,r,u=frame(cam);center=np.asarray(c['raster']['target']);vertical0=float(center@u);out=[]
 assert np.array_equal(r,np.array([0,0,1.]))
 for z in c['sourceObservedSectionZStationsM']:
   j=int(np.floor(S/2+(z-center[2])*sc+.5));lo=max(j-1,0);hi=min(j+2,S);ids=np.flatnonzero(m[:,lo:hi].any(1))
   if len(ids):out.append([vertical0+(S/2-float(ids.max()))/sc,vertical0+(S/2-float(ids.min()))/sc])
   else:out.append([None,None])
 return out
def compare(m0,m1,refsec,fitsec):
 u=m0|m1;iou=float((m0&m1).sum()/max(u.sum(),1));err=[]
 for a,b in zip(refsec,fitsec):
    if a[0]is None:continue
    err.extend([10.,10.]if b[0]is None else [abs(a[0]-b[0])*1000,abs(a[1]-b[1])*1000])
 assert err
 return {'iou':iou,'actualObservedSectionEndpointMAEMm':float(np.mean(err)),'actualTargetValidSectionCount':len(err)//2,'objectiveMm':float(np.mean(err)+5*(1-iou))}
