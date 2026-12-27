"""Match sparse oriented curves with a smooth, near-identity displacement field.
Fits physical mesh handle offsets; neither a reference image nor a visible
outline is sampled at runtime. Symmetric nearest neighbours, orientation,
smoothness, maximum displacement and a strain bound protect intermediate turns.
"""
import json,sys,base64
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
def solve(data,cfg):
 shape=(47,49);lo,hi=np.array(cfg['bounds'],float);X=np.linspace(lo[0],hi[0],shape[1]);Y=np.linspace(lo[1],hi[1],shape[0]);gx,gy=np.meshgrid(X,Y);grid=np.stack((gx,gy),-1);Fout=[];scores={};unit=.12
 for k in cfg['fitYaw']:
  a=cfg['cameraYaw'][str(k)];st=data[str(a)];S,T=(np.asarray(st[key],float) for key in ['source','target']);q=.003333333333*(st['chin'][1]-st['crown'][1])*cfg['mmPerPixel']
  def metric(v):return (np.asarray(st['crown'])-cfg['jointPixel'])*[cfg['mmPerPixel'],-cfg['mmPerPixel']]+(v-[170,12])*[q,-q]
  orig=metric(S[:,:2]);tar=metric(T[:,:2]);normS=S[:,2:]*[1,-1];normT=T[:,2:]*[1,-1];F=np.zeros((*shape,2));stiff=6.3;g0=grid.reshape(-1,2)
  match=lambda pt,norm:np.hstack((pt,norm*stiff))
  def get(P):return RegularGridInterpolator((Y,X),F,bounds_error=False,fill_value=0)(P[:,::-1])
  for i in range(7):
   cur=orig+get(orig);s=match(cur,normS);t=match(tar,normT);df,ix=cKDTree(t).query(s);db,ix2=cKDTree(s).query(t);base=np.concatenate((orig,orig[ix2]));rhs=np.concatenate((tar[ix]-cur,tar-cur[ix2]));ds=np.r_[df,db];good=ds<19;norm=np.concatenate((normT[ix],normT));rhs=(rhs*norm).sum(1)[:,None]*norm*.88+rhs*.12
   # A blurred weighted scatter solves a local regularized update. Keep
   # tangential drift weak; correspondences near a fork can otherwise cross.
   # No neutral offset at unobserved positions.
   idx,dummy=None,None
   diff=base[good,None,:]-g0[None,:,:];W=np.exp(-np.sum(diff*diff,axis=2)/(2*7.5**2))*np.exp(-(ds[good,None]/14.)**2);den=2.+W.sum(0);
   upd=((W.T@rhs[good])/den[:,None]).reshape(*shape,2);F+=.68*upd
   F=nd.gaussian_filter(F,(.42,.42,0));l=np.linalg.norm(F,axis=2,keepdims=True);F*=np.minimum(1,11./np.maximum(l,.001))
   # Bound actual local strain rather than clamping independent axes.
   dy,dx=np.gradient(F,Y,X,axis=(0,1));mag=np.linalg.svd(np.stack((dx,dy),axis=-1),compute_uv=False)[:,:,0];F+=np.clip((mag-.48)*2,0,.76)[:,:,None]*(nd.gaussian_filter(F,(1.05,1.05,0))-F)
   if i==0:before=float(np.mean(np.r_[df,db]))
  if a==0:F[:]=0
  n=match(orig+get(orig),normS);t=match(tar,normT);after=float(np.r_[cKDTree(t).query(n)[0],cKDTree(n).query(t)[0]].mean());scores[a]=[round(before,2),round(after,2)];Fout.append(F)
 print('mean oriented correspondence distance (mm including normal penalty; fit only)',scores)
 packed=np.clip(np.rint(np.array(Fout)/unit+128),0,255).astype('uint8');return dict(grid=list(shape),bounds=cfg['bounds'],unit=unit,angles=[cfg['cameraYaw'][str(k)] for k in cfg['fitYaw']],rg=base64.b64encode(packed.tobytes()).decode())
if __name__=='__main__':
 from pathlib import Path
 load=lambda p:json.loads(Path(p).read_text());Path(sys.argv[3]).write_text(json.dumps(solve(load(sys.argv[1]),load(sys.argv[2])),separators=(',',':'))+'\n')
