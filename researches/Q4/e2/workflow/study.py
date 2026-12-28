"""Actual R212 upper lash split/rebind experiment, staged build then evaluate."""
import argparse,copy,hashlib,json,struct,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
from scipy.spatial import cKDTree

SRC='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
REF='605dab887b5e35854bf3aee477b8554b2657e80d96126998b021dd9f6cf5ec35'
SIDES=[(58,59,60,61,65,66,67,68,69),(71,72,73,74,78,79,80,81,82)]
KEYS=['Blink_1_3','Blink_2_3','Blink','ClosedSmile']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
class GLB:
 def __init__(self,p):
  b=Path(p).read_bytes();l=struct.unpack_from('<I',b,12)[0];self.j=json.loads(b[20:20+l]);self.b=bytearray(b[28+l:]);self.old=len(self.b)
 def arr(self,k):
  a=self.j['accessors'][k];v=self.j['bufferViews'][a['bufferView']];d=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],n),d,buffer=self.b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*d.itemsize),d.itemsize)).copy()
 def prim(self,i):return self.j['meshes'][self.j['nodes'][i]['mesh']]['primitives'][0]
 def data(self,i):
  p=self.prim(i);v=self.arr(p['attributes']['POSITION']).astype(float);f=self.arr(p['indices']).reshape(-1,3).astype(int);ks=[v]+[v+self.arr(t['POSITION']) for t in p.get('targets',[])]
  return np.asarray(ks),f
 def add(self,a,kind,typ=5126,target=None):
  dt={5126:'<f4',5125:'<u4'}[typ];a=np.ascontiguousarray(a,dtype=dt);self.b.extend(b'\0'*(-len(self.b)%4));off=len(self.b);self.b.extend(a.tobytes());v={'buffer':0,'byteOffset':off,'byteLength':a.nbytes}
  if target:v['target']=target
  self.j['bufferViews'].append(v);x={'bufferView':len(self.j['bufferViews'])-1,'componentType':typ,'count':len(a),'type':kind}
  if kind=='VEC3' or kind=='SCALAR':x['min']=a.reshape(len(a),-1).min(0).tolist();x['max']=a.reshape(len(a),-1).max(0).tolist()
  self.j['accessors'].append(x);return len(self.j['accessors'])-1
 def write(self,path):
  self.b.extend(b'\0'*(-len(self.b)%4));self.j['buffers'][0]['byteLength']=len(self.b);j=json.dumps(self.j,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
  Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(self.b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(self.b),0x004e4942)+self.b)

def source_rise(ref):
 rgb=np.array(Image.open(ref).convert('RGB'));assert rgb.shape==(724,2172,3);us=np.linspace(.08,.92,19)
 # Actual generated cells equal width; two source eyes reversed into nasal->temporal.
 curves=[]
 for cell in [1,2]:
  for a,b in [(317,207),(411,520)]:
   row=[]
   for t in us:
    x=round(a+(b-a)*t)+cell*724
    y,_=np.where(rgb[367:417,x-2:x+3].max(2)<86)
    row.append(float(np.median(y)+367) if len(y)>=3 else None)
   curves.append(row)
 amps=[];allrows=[]
 for e in range(2):
  a=np.array(curves[e],float);b=np.array(curves[2+e],float);d=a-b;ok=np.isfinite(d)
  # Endpoints are defined as chord of extrema sampled; preserve original canthi.
  i=np.flatnonzero(ok);d-=np.interp(us,[us[i[0]],us[i[-1]]],[d[i[0]],d[i[-1]]])
  basis=np.sin(np.pi*us)-np.sin(np.pi*us[0]);width=110 if e==0 else 109
  amp=float(np.dot(d[ok],basis[ok])/np.dot(basis[ok],basis[ok])/width)
  amps.append(amp);allrows.append({'closed_y':curves[e],'smile_y':curves[2+e],'relative_amplitude_per_eye_width':amp})
 return float(np.mean(amps)),{'sample_t':us.tolist(),'eyes':allrows,'mean_amplitude_per_eye_width':float(np.mean(amps))}

def split(v,f,lid):
 # Actual lid row0 has increasing |X|, first 49 vertices.
 u=np.abs(lid[:49,0]);y=lid[:49,1];w=u[-1]-u[0];t=(np.abs(v[:,0])-u[0])/w;cy=np.interp(np.abs(v[:,0]),u,y)
 up=v[:,1]-cy-(.008-(.008-.00135)*smooth((t-.63)/.19))
 down=cy-v[:,1]-(.008-(.008-.00115)*smooth((t-.80)/.13))
 # Clip by scalar affine within each original indexed triangle; create globally
 # shared barycentric vertices, retain original winding and area.
 sig=[up,down];weights=[];lookup={};faces=[[],[],[]]
 def intern(a):
  key=tuple((i,round(w,12)) for i,w in sorted(a.items()) if abs(w)>1e-12)
  if key not in lookup:lookup[key]=len(weights);weights.append(dict(key))
  return lookup[key]
 def val(a,s):return sum(w*s[i] for i,w in a.items())
 def clip(poly,s,pos):
  if not poly:return []
  out=[]
  for a,b in zip(poly,poly[1:]+poly[:1]):
   va,vb=val(a,s),val(b,s);ia=va>=0 if pos else va<=0;ib=vb>=0 if pos else vb<=0
   if ia:out.append(a)
   if ia!=ib:
    k=va/(va-vb);out.append({i:(1-k)*a.get(i,0)+k*b.get(i,0) for i in set(a)|set(b)})
  return out
 for tri in f:
  poly=[{int(i):1.} for i in tri];parts=[clip(clip(poly,up,False),down,False),clip(poly,up,True),clip(clip(poly,up,False),down,True)]
  for k,p in enumerate(parts):
   ids=[intern(a) for a in p];ids=list(dict.fromkeys(ids))
   for i in range(1,len(ids)-1):
    faces[k].append([ids[0],ids[i],ids[i+1]])
 F=[np.array(z,int) for z in faces];assert all(len(z)>0 for z in F)
 W=np.zeros((len(weights),len(v)))
 for j,a in enumerate(weights):
  for i,weight in a.items():W[j,i]=weight
 p=W@v
 assert np.max(np.abs(W.sum(1)-1))<2e-11
 # Actual roots are common indexed edges between each cut part and liner.
 def edges(z):
  k=np.sort(np.vstack([z[:,[0,1]],z[:,[1,2]],z[:,[2,0]]]),axis=1);u,n=np.unique(k,axis=0,return_counts=True);return set(map(tuple,u[n==1]))
 core=edges(F[0]);roots=[np.array(sorted(core&edges(z)),int) for z in F[1:]]
 assert all(len(r)>0 for r in roots)
 # Open split tessellation must retain actual physical surface area.
 def area(p,f):return np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1).sum()/2
 err=abs(area(v,f)-area(p,np.vstack(F)));assert err<1e-12
 return W,F,roots,{'original_vertices':len(v),'original_triangles':len(f),'shared_vertices':len(p),'triangles':[len(z) for z in F],'shared_seam_edges':[len(r) for r in roots],'rest_area_difference_m2':err,'width_mm':1000*w}

def frame(t):
 t=norm(t);u=norm(np.array([0,1.,0])-t*t[:,1,None]);n=norm(np.cross(t,u));n*=np.where(n[:,2,None]<0,-1,1);return t,u,n
def anchor(p,seg,ids):
 a,b=p[seg[:,0]],p[seg[:,1]];d=b-a
 u=np.clip(np.einsum('nsi,si->ns',p[ids,None]-a[None],d)/np.maximum((d*d).sum(1),1e-18),0,1)
 v=a[None]+u[...,None]*d[None];chosen=((p[ids,None]-v)**2).sum(2).argmin(1);i=np.arange(len(ids))
 t=u[i,chosen];e=seg[chosen];root=v[i,chosen];T,U,N=frame(p[e[:,1]]-p[e[:,0]]);rel=p[ids]-root
 return e,t,np.column_stack([(rel*T).sum(1),(rel*U).sum(1),(rel*N).sum(1)])
def root_fold(base,pose,F,roots,state):
 result=pose.copy()
 for k in [1,2]:
  seam=np.unique(roots[k-1]);ids=np.setdiff1d(np.unique(F[k]),seam);e,a,r=anchor(base,roots[k-1],ids)
  T,U,N=frame(pose[e[:,1]]-pose[e[:,0]]);root=(1-a[:,None])*pose[e[:,0]]+a[:,None]*pose[e[:,1]]
  if state==4:angle=np.deg2rad(12 if k==1 else 20);scale=.75
  else:
   q=state/3;angle=np.deg2rad((150 if k==1 else 35)*smooth(q));scale=1-.48*smooth(q)
  ca,sa=np.cos(angle),np.sin(angle);s=np.where(r[:,1]>=0,1,-1)
  uv=scale*(r[:,1]*ca-s*r[:,2]*sa);nv=scale*(s*r[:,1]*sa+r[:,2]*ca)
  result[ids]=root+r[:,0,None]*T+uv[:,None]*U+nv[:,None]*N
 return result

def smile_pose(p,kind,lid,optic,amp):
 x=np.abs(lid[:49,0]);w=x[-1]-x[0];t=np.clip((np.abs(p[:,0])-x[0])/w,0,1)
 fac=np.ones(len(p))
 if kind=='upper':fac=1-np.arange(len(p))//49/12
 if kind=='lower':fac=np.arange(len(p))//49/12
 q=p.copy();q[:,1]+=amp*w*np.sin(np.pi*t)*fac
 # Source optic front is single-valued in x/y except duplicated tip vertices;
 # retain frontmost z for duplicate coordinates, nearest fallback outside chart.
 xy,iv=np.unique(np.round(optic[:,:2],10),axis=0,return_inverse=True);z=np.full(len(xy),-np.inf);np.maximum.at(z,iv.reshape(-1),optic[:,2]);li=LinearNDInterpolator(xy,z);nn=NearestNDInterpolator(xy,z)
 def dep(a):
  zz=li(a);bad=~np.isfinite(zz);zz[bad]=nn(a[bad]);return zz
 q[:,2]+=dep(q[:,:2])-dep(p[:,:2])
 return q

def normal(p,F):
 n=np.zeros_like(p);d=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]])
 for k in range(3):np.add.at(n,F[:,k],d)
 return norm(n)
def set_targets(g,i,states):
 node=g.j['nodes'][i];m=g.j['meshes'][node['mesh']];p=m['primitives'][0];p['targets'].append({'POSITION':g.add(states[4]-states[0],'VEC3',target=34962)})
 m['weights']=[0]*4;m['extras']['targetNames']=KEYS
def replacement(g,idx,states,F,material,name):
 oldnode=g.j['nodes'][idx];old=copy.deepcopy(oldnode);old['name']=name
 nm=normal(states[0],F)
 pr={'attributes':{'POSITION':g.add(states[0],'VEC3',target=34962),'NORMAL':g.add(nm,'VEC3',target=34962)},'indices':g.add(F.ravel(),'SCALAR',5125,34963),'material':material,'mode':4,'targets':[{'POSITION':g.add(a-states[0],'VEC3',target=34962)} for a in states[1:]]}
 m={'primitives':[pr],'weights':[0]*4,'extras':{'targetNames':KEYS}}
 old['mesh']=len(g.j['meshes']);g.j['meshes'].append(m);return old

def build(args):
 d=args.out;d.mkdir(parents=True,exist_ok=True);assert sha(args.baseline)==SRC and sha(args.reference)==REF
 a=GLB(args.baseline);A=GLB(args.baseline);B=GLB(args.baseline);amp,obs=source_rise(args.reference);info=[];cache={};mot={'A':[],'B':[]}
 for side,ids in enumerate(SIDES):
  par,up,lo,op,water,l1,l2,l3,lash=ids
  lid,lf=a.data(up);optic,of=a.data(op);lashP,lF=a.data(lash)
  W,F,roots,row=split(lashP[0],lF,lid[0]);info.append(row)
  raw5=np.concatenate([lashP,smile_pose(lashP[3],'lash',lid[0],optic[0],amp)[None]])
  sA=np.asarray([W@p for p in raw5]);sB=sA.copy()
  for k in range(1,5):sB[k]=root_fold(sA[0],sA[k],F,roots,k)
  assert np.array_equal(sA[0],sB[0]);allF=np.vstack(F);mat=a.prim(lash)['material']
  A.j['nodes'][lash]=replacement(A,lash,sA,allF,mat,a.j['nodes'][lash]['name']);mot['A'].append(lash)
  parts=[]
  for n,z in enumerate(F):
   vi=np.unique(z);local=np.searchsorted(vi,z);suffix=['liner','upper_clump','down_clump'][n]
   node=replacement(B,lash,sB[:,vi],local,mat,a.j['nodes'][lash]['name']+'_'+suffix)
   if n==0:B.j['nodes'][lash]=node;ni=lash
   else:ni=len(B.j['nodes']);B.j['nodes'].append(node);B.j['nodes'][par]['children'].append(ni)
   mot['B'].append(ni);parts.append(ni)
  cache[f'A{side}']=sA;cache[f'B{side}']=sB;cache[f'F{side}']=allF;cache[f'Fclump{side}']=np.concatenate([np.zeros(len(F[0]),bool),np.ones(len(F[1])+len(F[2]),bool)])
  cache[f'root{side}']=np.unique(np.vstack(roots));row['B_nodes']=parts;row['A_node']=lash
  for ni,kind in [(up,'upper'),(lo,'lower'),(water,'water'),(l1,'lash'),(l2,'lash'),(l3,'lash')]:
   k,f=a.data(ni);p=smile_pose(k[3],kind,lid[0],optic[0],amp);new=np.concatenate([k,p[None]])
   for arm,g in [('A',A),('B',B)]:set_targets(g,ni,new);mot[arm].append(ni)
   cache[f'common{ni}']=new;cache[f'commonF{ni}']=f
  cache[f'common{op}']=np.repeat(optic,5,axis=0);cache[f'commonF{op}']=of
 # Standard glTF weights animation. Existing original 29 clips unchanged.
 for arm,g in [('A',A),('B',B)]:
  tt=g.add(np.array([0,.14,.28,.42,.68,.94,1.10]),'SCALAR');vv=np.asarray([[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,1,0],[0,0,0,0]],dtype=float)
  weights=g.add(vv.ravel(),'SCALAR');g.j['animations'].append({'name':'Q4_e2_Blink_CloseSmile_Open','samplers':[{'input':tt,'output':weights,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':i,'path':'weights'}} for i in mot[arm]]})
  g.write(d/f'{arm}.glb')
  assert bytes(g.b[:g.old])==bytes(a.b)
 np.savez_compressed(d/'private-pose-audit.npz',**cache)
 save(d/'freeze.json',{'source_sha':SRC,'reference_sha':REF,'protocol_sha':sha(args.protocol),'driver_sha':sha(__file__),'source_observation':obs,'split':info,'A_sha':sha(d/'A.glb'),'B_sha':sha(d/'B.glb'),'geometry_sha':sha(d/'private-pose-audit.npz'),'scope':'Actual original R212 morphs and same shared smile deformation; private arrays deterministic from source.'})
 print((d/'freeze.json').read_text())

def eval_(args):
 import sys
 sys.path.insert(0,str(args.qa));from strict_crossing_gate import exact,cross_exact
 d=args.out;fr=json.loads((d/'freeze.json').read_text());assert fr['geometry_sha']==sha(d/'private-pose-audit.npz');assert fr['A_sha']==sha(d/'A.glb') and fr['B_sha']==sha(d/'B.glb')
 data=np.load(d/'private-pose-audit.npz');out=[]
 def area(p,f):return .5*np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)
 def blend(ks,k,u):return ks[k]*(1-u)+ks[k+1]*u
 for side,ids in enumerate(SIDES):
  _,up,lo,op,water,l1,l2,l3,lash=ids;F=data[f'F{side}'];cl=data[f'Fclump{side}'];R=data[f'root{side}'];ksA=data[f'A{side}'];ksB=data[f'B{side}'];a0=area(ksA[0],F);common=[(i,data[f'common{i}'],data[f'commonF{i}']) for i in [up,lo,op,water,l1,l2,l3]]
  for phase,n in [('blink',18),('smile',6)]:
   for i in range(n+1):
    t=i/n;s=t*3 if phase=='blink' else 3+t;k=min(3,int(s));u=s-k
    poses=[blend(ksA,k,u),blend(ksB,k,u)];rootgap=1000*np.linalg.norm(poses[0][R]-poses[1][R],axis=1).max()
    for arm,p in zip(['A','B'],poses):
     ar=area(p,F);rat=ar/np.maximum(a0,1e-30)
     crossing=exact(p,F,np.ones(len(F),bool))
     cross={}
     for ni,c,f in common:
      cp=blend(c,k,u)
      pairs=cross_exact(p,F,cp,f);cross[str(ni)]=int(len(pairs))
     out.append({'side':side,'phase':phase,'t':t,'arm':arm,'root_gap_mm':float(rootgap),'clump_p10_area_ratio':float(np.percentile(rat[cl],10)),'clump_near_collapse':int(np.sum(rat[cl]<.1)),'degenerate':int(np.sum(ar<1e-12)),'self_strict_pairs':int(len(crossing)),'other_strict_pairs':cross,'total_strict_pairs':int(len(crossing)+sum(cross.values()))})
    if i%6==0:print(side,phase,i,'completed',flush=True)
 totals={}
 for phase in ['blink','smile']:
  for arm in ['A','B']:
   rr=[r for r in out if r['phase']==phase and r['arm']==arm and (phase=='smile' or r['t']>0)]
   totals[phase+'_'+arm]={'mean_clump_near_collapse':float(np.mean([r['clump_near_collapse'] for r in rr])),'mean_clump_p10_area_ratio':float(np.mean([r['clump_p10_area_ratio'] for r in rr])),'total_strict_pairs':sum(r['total_strict_pairs'] for r in rr),'max_strict_pairs':max(r['total_strict_pairs'] for r in rr),'max_degenerate':max(r['degenerate'] for r in rr)}
 a=totals['blink_A']['mean_clump_near_collapse'];b=totals['blink_B']['mean_clump_near_collapse'];pairs=zip(out[::2],out[1::2]);rr=list(pairs)
 gates={'neutral_exact':all(np.array_equal(data[f'A{i}'][0],data[f'B{i}'][0]) for i in range(2)),'seam_gap':max(r['root_gap_mm'] for r in out)<=.001,'collapse_reduction':a>0 and b<=.75*a,'no_extra_strict_every_pose':all(v['total_strict_pairs']<=u['total_strict_pairs'] for u,v in rr),'no_extra_degenerate_every_pose':all(v['degenerate']<=u['degenerate'] for u,v in rr)}
 save(d/'result.json',{'freeze_sha':sha(d/'freeze.json'),'rows':out,'summary':totals,'numeric_gates':gates,'numeric_all_pass':all(gates.values()),'area_scope':'same refined rest parent triangles; true local coordinates; actual morph key interpolation; strict crossings only'})
 print(json.dumps({'summary':totals,'gates':gates},indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','evaluate']);p.add_argument('--baseline',type=Path);p.add_argument('--reference',type=Path);p.add_argument('--protocol',type=Path,default=Path(__file__).with_name('protocol.md'));p.add_argument('--out',type=Path,required=True);p.add_argument('--qa',type=Path);a=p.parse_args()
 if a.stage=='build':build(a)
 else:eval_(a)
if __name__=='__main__':main()
