"""Exact native structured shell readback; two actual guides and approximate
body capsules derived from the same real original bind geometry."""
from pathlib import Path
import os,json,hashlib
import numpy as np
from glb_io import GLB
D=Path(__file__).parent
R=Path(os.environ['E3_REPO'])
ROLE={
'pilot':{'file':os.environ['E3_PILOT_GLB'],'sha':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede','node':192,'nu':50,'nv':46,'thickness':.0036,'outward':[1,0,0],'body':[190,191],'neighbors':[192,195],'sourceControlCount':150+12+18+32},
'willow':{'file':os.environ['E3_WILLOW_GLB'],'sha':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751','node':285,'nu':35,'nv':32,'thickness':.0018,'outward':[-1,0,0],'body':[199,200,201,213,225,226,229,230,233,267,270,304,307],'neighbors':[248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,236,239],'sourceControlCount':30}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def gridmap(g,role):
 i=role['node'];nu=role['nu'];nv=role['nv'];W=nu+1;N=W*(nv+1);T=4*nu*nv+4*(nu+nv)
 p=g.arr(g.prim(i)['attributes']['POSITION']);f=g.faces(i);base=[]
 for j in range(nv):
  for k in range(nu):
   a=j*W+k;base.extend([[a,a+1,a+W],[a+1,a+W+1,a+W]])
 ff=np.asarray(base);known=np.vstack([ff,ff[:,[0,2,1]]+N]);given=f[:len(known)]
 rev={}
 for a,b in zip(known.ravel(),given.ravel()):
  if a in rev and rev[a]!=b:raise ValueError('Actual structured index mismatch')
  rev[a]=b
 assert len(rev)==2*N and len(set(rev.values()))==2*N
 m=np.asarray([rev[j] for j in range(2*N)]);ix=np.unique(f[:T]);rim=np.setdiff1d(ix,m);lookup={tuple(p[k]):k for k in m};rm=np.asarray([lookup[tuple(p[k])] for k in rim])
 assert len(ix)==2*N+4*(nu+nv+2);assert np.array_equal(p[rim],p[rm])
 return m,rim,rm,ix,T
def bind_points(g,i):
 s=g.j['skins'][g.j['nodes'][i]['skin']];iv=g.arr(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);return {g.j['nodes'][k]['name']:np.linalg.inv(iv[j])[:3,3] for j,k in enumerate(s['joints'])}
def capsule_setup(g,role):
 i=role['node'];pts=bind_points(g,i)
 pairs=[('pelvis','spine_01'),('spine_01','spine_02'),('spine_02','spine_03')]+[(a+'_'+s,b+'_'+s) for s in ['l','r'] for a,b in [('thigh','calf'),('calf','foot'),('upperarm','lowerarm'),('lowerarm','hand')]]
 pp=np.vstack([g.arr(g.prim(j)['attributes']['POSITION']).astype(float) for j in role['body']]);a=np.array([pts[n] for n,m in pairs]);b=np.array([pts[m] for n,m in pairs]);delta=b-a
 t=np.clip(np.einsum('nsi,si->ns',pp[:,None]-a,delta)/np.sum(delta**2,axis=1),0,1);v=a[None]+t[...,None]*delta[None]
 dist=np.linalg.norm(pp[:,None]-v,axis=-1);chosen=dist.argmin(1)
 cap=[]
 for k,(n,m) in enumerate(pairs):
  q=dist[chosen==k,k];assert len(q)>30
  cap.append({'a':a[k].tolist(),'b':b[k].tolist(),'r':float(np.quantile(q,.98)),'sourceVertexCount':len(q),'names':[n,m]})
 return cap
def main():
 guide={}
 for name,r in ROLE.items():
  assert sha(r['file'])==r['sha'];g=GLB(r['file']);m,rim,rm,ix,T=gridmap(g,r);nu,nv=r['nu'],r['nv'];N=(nu+1)*(nv+1);P=g.arr(g.prim(r['node'])['attributes']['POSITION']);grid=P[m].reshape(2,nv+1,nu+1,3);cap=capsule_setup(g,r)
  left=grid[1,::-1,0];right=grid[1,::-1,-1]
  d=np.linalg.norm(grid[0]-grid[1],axis=-1)
  X=[]
  for i,n in enumerate(g.j['nodes']):
   if 'mesh' in n:X.append(g.world(i))
  W=np.vstack(X);foot=[g.M(i)[:3,3] for i,n in enumerate(g.j['nodes']) if n.get('name') in ['foot_l','foot_r']]
  out={k:v for k,v in r.items() if k!='file'};out.update({'gridMap':m.tolist(),'rimIds':rim.tolist(),'rimHostIds':rm.tolist(),'actualPanelRows':ix.tolist(),'actualPanelTriangleCount':int(T),'rawGridRows':int(2*N),'exactDuplicateRimCount':len(rim),'originalThicknessMinMedianMaxM':np.percentile(d,[0,50,100]).tolist(),'innerBorderLeft':left.tolist(),'innerBorderRight':right.tolist(),'avoid':cap,'worldMin':W.min(0).tolist(),'worldMax':W.max(0).tolist(),'footAnchorWorld':np.mean(foot,axis=0).tolist()})
  # Actual global bounds source registration include original hair/feet; no
  # per-candidate or per-view scale modification.
  guide[name]=out
  print(name,len(ix),T,'actual thickness',np.percentile(d,[0,50,100]),'radii',[round(x['r']*1000,1) for x in cap],'world H',W[:,1].max()-W[:,1].min(),flush=True)
 save(D/'guides.json',guide)
if __name__=='__main__':main()
