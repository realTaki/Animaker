"""Actual native GLB geometry/pose readback, source attributes, true shape and strict contact."""
import sys,json,hashlib,ctypes as C,subprocess,time,collections,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,binary_erosion
from PIL import Image
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
from reduce import repair,topo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
names=['PC-original-copy','Mobile-original-copy','PC-13000','PC-12126'];states=['rest','Elbow_L_60','Knee_L_60','Finger_L_curl','Combined_L','All_M_half'];views=[0,45,90,180];S=360;center=np.array([0,.59,.035]);span=1.40
def inspect(name):
 src='Mobile'if name.startswith('Mobile')else'PC';d=dict(np.load(D/(src+'-source-private.npz')));a=PosedGLB(D/(name+'.glb'));lin=np.load(D/(name+'-lineage.npz'));p=a.doc['meshes'][0]['primitives'][0];at=p['attributes'];v=a.array(at['_SOURCE_VERTEX_ID']).ravel().astype(int);assert np.array_equal(v,lin['render_source_vertex'])
 assert np.array_equal(a.array(at['POSITION']),d['P'][v].astype('f4'));I=a.array(p['indices']).ravel().reshape(-1,3);assert np.array_equal(v[I],lin['physical_source_F'])
 # Verify every source per-corner UV and normal; any adopted endpoint corner uses that exact vertex's original unique source attributes.
 f=d['F'];ids=lin['physical_source_face'];F=lin['physical_source_F'];first={}
 for i,row in enumerate(f):
  for k,n in enumerate(row):
   if n not in first:first[n]=(i,k)
 n=A=[];uv=np.empty((len(F),3,4,2));normal=np.empty((len(F),3,3))
 for j,(fi,row)in enumerate(zip(ids,F)):
  for k,s in enumerate(row):
   i0,k0=(fi,k)if f[fi,k]==s else first[s];uv[j,k]=d['UV'][i0,k0];normal[j,k]=d['N'][i0,k0]
 for i in range(4):assert np.array_equal(a.array(at[f'TEXCOORD_{i}'])[I],uv[:,:,i,:].astype('f4'))
 assert np.array_equal(a.array(at['NORMAL'])[I],normal.astype('f4'))
 W,rep=repair(d);J=a.array(at['JOINTS_0']).astype(int);w=a.array(at['WEIGHTS_0']);dense=np.zeros((len(v),60))
 for k in range(4):np.add.at(dense,(np.arange(len(v)),J[:,k]),w[:,k])
 delta=float(np.max(np.abs(dense-W[v]/W[v].sum(1,keepdims=True))));assert delta<2e-7
 assert a.doc['meshes'][0]['extras']['targetNames']==d['morph_names'].tolist()
 for i,t in enumerate(p['targets']):
  assert np.array_equal(a.array(t['POSITION']),d['morphP'][i,v].astype('f4'));assert np.array_equal(a.array(t['NORMAL']),d['morphN'][i,v].astype('f4'))
 B=a.array(a.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);assert np.array_equal(B,np.linalg.inv(d['bind']).astype('f4'))
 assert a.doc['skins'][0]['joints']==list(range(60))
 # Physical source vertex map excludes attribute seams; retained source vertices exact on all sampled native poses.
 ids,first,rev=np.unique(v,return_index=True,return_inverse=True);f0=rev[I];ps={};allp={}
 for state in states:
  if state=='rest':z=a.parts()[0].points
  elif state=='All_M_half':z=a.parts(morphs={'All_M':.5})[0].points
  else:z=a.parts(clip=state,time=1)[0].points
  assert np.isfinite(z).all()and np.max(np.abs(z-z[first][rev]))<1e-10
  ps[state]=z[first];allp[state]=z
 return {'P':ps,'F':f0,'ids':ids,'source':src,'lineage':lin,'W':W,'origP':d['P'],'joints':d['joints'],'readback':{'T':len(F),'physical_used_V':len(ids),'renderV':len(v),'all_four_UV_corners_exact':True,'all_source_position_and_normal_corner_exact':True,'source_morph_P_and_N_channels_exact':98,'skin_weight_max_delta':delta,'source_inverse_bind_float32_exact':True,'native_pose_samples':len(states),'source_rest_vertex_max_displacement_m':float(np.max(np.linalg.norm(ps['rest']-d['P'][ids],axis=1))),'source_deformation_max_mm':{s:float(np.max(np.linalg.norm(q-ps['rest'],axis=1))*1000)for s,q in ps.items()}}}
def normals(P,F):
 C0=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n=np.zeros_like(P)
 for j in range(3):np.add.at(n,F[:,j],C0)
 unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-30)
 return unit(n),unit(C0)
def init():
 p=D/'raster.so'
 if not p.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(D/'raster.cpp'),'-o',str(p)],check=True)
 x=C.CDLL(str(p));x.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];return x
def ptr(x):return C.c_void_p(x.ctypes.data)
def raster(lib,P,F,yaw,cam_center=center,cam_span=span):
 y=np.deg2rad(yaw);z=np.array([np.sin(y),0,np.cos(y)]);x=np.array([np.cos(y),0,-np.sin(y)]);B=np.stack([x,np.cross(z,x),z],axis=1);Q=(P-cam_center)@B;Q[:,:2]*=S/cam_span;Q[:,1]*=-1;Q[:,:2]+=S/2;Q=np.ascontiguousarray(Q)
 n,fn=normals(P,F);n=np.ascontiguousarray(n@B);fn=np.ascontiguousarray(fn@B);F=np.ascontiguousarray(F,dtype='i4');O=np.zeros(len(F),'i4');light=np.array([-.4,.65,1.]);light/=np.linalg.norm(light)
 dep=np.full((S,S),-np.inf,'f8');ids=np.full((S,S),-1,'i4');face=ids.copy();imgs=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(Q),ptr(n),ptr(fn),ptr(F),len(F),ptr(O),ptr(light),.38,.62,.65,.62,ptr(dep),ptr(ids),ptr(face),*[ptr(a)for a in imgs])
 return ids>=0,imgs[0],imgs[2],dep
def score(a,b):
 u=a|b;i=a&b
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 return {'IoU':float(i.sum()/u.sum()),'symmetric_contour_px':float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)}
def sample(P,F,n,rng):
 tt=P[F];ar=np.linalg.norm(np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0]),axis=1);ids=rng.choice(len(tt),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,tt[ids])
def pointtri(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;dist=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);z-=np.clip(g,0,1)[:,None]*h;dist=np.minimum(dist,np.einsum('ij,ij->i',z,z))
 return float(dist.min())
def nearest(q,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[]
 for x,ix in zip(q,ij):
  d=math.sqrt(pointtri(x,t[ix]));ids=tree.query_ball_point(x,d+rad+1e-12)
  assert ids;out.append(math.sqrt(pointtri(x,t[ids])))
 return np.array(out)
def surface(aP,aF,bP,bF,seed):
 rng=np.random.default_rng(seed);u=sample(aP,aF,650,rng);v=sample(bP,bF,650,rng);s=np.r_[nearest(u,bP,bF),nearest(v,aP,aF)]*1000
 return {'mean_mm':float(s.mean()),'RMS_mm':float(np.sqrt((s*s).mean())),'p95_mm':float(np.quantile(s,.95)),'max_mm':float(s.max()),'samples_per_direction':650}
def main():
 t=time.monotonic();models={n:inspect(n)for n in names};results={'readback':{n:m['readback']for n,m in models.items()},'state_metrics':{},'selected_protected_checks':{},'scope':'Direct native standard GLB binary skin/clip/morph readback, same source axis, actual CPU geometry raster and exact proper strict triangle witnesses. Surface metrics sampled bidirectionally with exact point-triangle nearest search (centroid-tree radius bound); not exhaustive proof or swept collision.'}
 lib=init();D.mkdir(exist_ok=True);outdir=D/'frames';outdir.mkdir()
 base=models[names[0]]
 # Exact sampled PC retained posed vertices: native pose data uses identical source IDs/weights.
 for nm in names[2:]:
  m=models[nm];pos=np.searchsorted(base['ids'],m['ids']);assert np.array_equal(base['ids'][pos],m['ids'])
  results['selected_protected_checks'][nm]={s:float(np.max(np.abs(base['P'][s][pos]-m['P'][s])))for s in states}
  assert max(results['selected_protected_checks'][nm].values())==0
 for si,s in enumerate(states):
  metrics={};same={}
  for nm,m in models.items():
   p=m['P'][s];f=m['F'];plane=topo(p,f);pairs=exact(p,f,np.ones(len(f),bool))
   # Region-level witnesses classified by same source weight semantics.
   w=m['W'][m['ids']];J=m['joints'];tags=[('hands',('Hand','Proximal','Intermediate','Distal')),('feet',('Foot','Toe')),('legs',('UpperLeg','LowerLeg')),('arms',('UpperArm','LowerArm','Shoulder')),('neck',('Neck','Head')),('torso',('Hips','Spine','Chest','Breast'))]
   mass=np.stack([w[:,[i for i,j in enumerate(J)if any(x in j for x in tag)]].sum(1)for _,tag in tags],1);fr=mass[f].mean(1).argmax(1);pc=collections.Counter('|'.join(sorted([tags[fr[i]][0],tags[fr[j]][0]]))for i,j in pairs)
   metrics[nm]={'topology':plane,'strict_pairs':len(pairs),'strict_pairs_regions':dict(pc)}
   for y in views:
    mask,clay,wire,dep=raster(lib,p,f,y);same[nm,y]=mask
    if s in ('rest','Combined_L','Finger_L_curl','Knee_L_60','Elbow_L_60'):
     Image.fromarray(clay).save(outdir/f'{nm}-{s}-{y}-clay.png');Image.fromarray(wire).save(outdir/f'{nm}-{s}-{y}-wire.png')
   if nm!=names[0]:
    metrics[nm]['surface_vs_PC']=surface(base['P'][s],base['F'],p,f,20261228+si)
    metrics[nm]['silhouette_vs_PC']={str(y):score(same[names[0],y],same[nm,y])for y in views}
    metrics[nm]['new_region_contact_categories']=sorted(set(pc)-set(metrics[names[0]]['strict_pairs_regions']))
   print(s,nm,len(pairs),metrics[nm].get('surface_vs_PC',{}).get('RMS_mm'),flush=True)
  results['state_metrics'][s]=metrics
 results['command_compute_seconds']=time.monotonic()-t
 (D/'evaluation.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
