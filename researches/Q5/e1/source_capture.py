"""Prepare true masks and a coarse NON-cue context, or render new held truth after freeze."""
import argparse, hashlib, json, pathlib, time, struct
import numpy as np
from PIL import Image
D=pathlib.Path(__file__).resolve().parent
C=json.loads((D/'config.json').read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,x):pathlib.Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def camera(yaw,elevation,target,scale):
 a,e=np.radians([yaw,elevation]);near=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)]);right=np.array([np.cos(a),np.sin(a),0]);up=np.cross(near,right);R=np.stack([right,up,near])
 return dict(yaw_deg=yaw,elevation_deg=elevation,R=R.tolist(),target=np.asarray(target).tolist(),scale=scale)
def source(root):
 inv=json.loads((root/'private-component-receipt.json').read_text());data={x['name']:x for x in json.loads((root/'private-geometry-arrays.json').read_text())}
 B=next(o for o in inv['objects']if o['name']=='Body');hair=B['groups'][0]['components'];assert [x['T']for x in hair][15]==50 and hair[8]['T']==74 and hair[7]['T']==60
 def ti(i):return np.array(hair[i]['triangle_indices'],np.int32)
 def part(name,src,ids,color):
  d=data[src];I=np.array(d['I'],np.int32);ids=np.arange(len(I),dtype=np.int32)if ids is None else np.asarray(ids,np.int32)
  used=np.unique(I[ids]);return dict(name=name,P=np.asarray(d['P'])[used],I=np.searchsorted(used,I[ids]).astype(np.int32),N=np.asarray(d['N'])[ids],color=np.array(color))
 D=data['Body'];BP=np.array(D['P']);BI=np.array(D['I']);M=np.array(D['mat']);V=BP[BI];neck=np.flatnonzero((M==1)&(V[...,2].min(1)>=1.185)&(abs(V[...,0]).max(1)<.18))
 ps=[part('Face','Face',None,[230,220,206]),part('Face_Eye','Face_Eye',None,[230,220,206]),part('Brow','Brow',None,[63,56,48]),part('EyeStar','EyeStar',None,[226,228,223]),part('Hair_and_symmetric_trim','Body',np.concatenate([ti(i)for i in range(len(hair))if i not in [7,8,15,16,17]]),[205,189,145]),part('iris','Body',ti(7),[81,145,120]),part('ornament','Body',ti(8),[132,98,158]),part('patch','Body',ti(15),[35,43,58]),part('glints','Body',np.concatenate([ti(16),ti(17)]),[225,226,217]),part('Upper_bust_original_triangles','Body',neck,[208,201,186])]
 P=np.concatenate([p['P']for p in ps[:-1]]);lo,hi=P.min(0),P.max(0)
 target=np.array([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,1.40]);scale=C['raster']*.80/max(hi[0]-lo[0],hi[1]-lo[1],.33)
 return ps,target,scale,inv
def raster(parts,cam,*,normal_shade=False):
 W=C['raster'];R=np.array(cam['R']);c=np.array(cam['target']);s=cam['scale'];near=R[2];light=np.array([-.36,.75,.78])@R;light/=np.linalg.norm(light)
 z=np.full((W,W),-np.inf);lab=np.zeros((W,W),np.uint8);rgb=np.zeros((W,W,3),np.float32)+[39,42,49]
 for j,p in enumerate(parts):
  P=p['P'];I=p['I'];u=(P-c)@R.T;T=np.c_[u[:,0]*s+W/2,W/2-u[:,1]*s,u[:,2]][I]
  fn=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]);vis=fn@near>0
  if normal_shade and 'N'in p:shade=.48+.52*np.clip(p['N']@light,0,1)
  else:
   unit=fn/np.maximum(np.linalg.norm(fn,axis=1)[:,None],1e-15);shade=np.repeat((.48+.52*np.clip(unit@light,0,1))[:,None],3,axis=1)
  for k in np.flatnonzero(vis):
   A,B,Q=T[k];lo=np.maximum(0,np.floor(T[k,:,:2].min(0)).astype(int));hi=np.minimum(W-1,np.ceil(T[k,:,:2].max(0)).astype(int))
   if (lo>hi).any():continue
   den=(B[1]-Q[1])*(A[0]-Q[0])+(Q[0]-B[0])*(A[1]-Q[1])
   if abs(den)<1e-9:continue
   xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5)
   a=((B[1]-Q[1])*(xx-Q[0])+(Q[0]-B[0])*(yy-Q[1]))/den;b=((Q[1]-A[1])*(xx-Q[0])+(A[0]-Q[0])*(yy-Q[1]))/den;d=1-a-b;v=a*A[2]+b*B[2]+d*Q[2];sl=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
   hit=(a>=-1e-8)&(b>=-1e-8)&(d>=-1e-8)&(v>z[sl])
   z[sl][hit]=v[hit];lab[sl][hit]=p.get('label',j+1)
   sh=a*shade[k,0]+b*shade[k,1]+d*shade[k,2];rgb[sl][hit]=sh[hit,None]*p['color']
 return z,lab,rgb.clip(0,255).astype(np.uint8)
def context(parts):
 out=[]
 for lab in [1,2,3,4,5,10]:
  q=parts[lab-1];P,I=q['P'],q['I'];idx=np.floor(P/C['context_voxel_m']+.5).astype(int);_,inv=np.unique(idx,axis=0,return_inverse=True)
  n=np.bincount(inv);Q=np.zeros((len(n),3));np.add.at(Q,inv,P);Q/=n[:,None];F=inv[I];F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
  norm=np.linalg.norm(np.cross(Q[F[:,1]]-Q[F[:,0]],Q[F[:,2]]-Q[F[:,0]]),axis=1);F=F[norm>1e-14]
  # Remove duplicate triangles only if same unoriented vertex set; keep original surviving winding.
  _,ix=np.unique(np.sort(F,axis=1),axis=0,return_index=True);F=F[np.sort(ix)]
  out.append(dict(name=q['name'],P=Q,I=F,color=q['color'],label=lab))
 return out
def load_context(path):
 a=np.load(path,allow_pickle=False);return [dict(P=a[f'{i}P'],I=a[f'{i}I'],color=a[f'{i}C'],label=int(a[f'{i}L'])) for i in range(int(a['count']))]
def save_context(path,parts):
 a={'count':len(parts)}
 for i,p in enumerate(parts):
  a.update({f'{i}P':p['P'],f'{i}I':p['I'],f'{i}C':p['color'],f'{i}L':p['label']})
 np.savez_compressed(path,**a)
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','held']);a.add_argument('--source',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);a.add_argument('--freeze',type=pathlib.Path);args=a.parse_args()
 if args.out.exists():raise FileExistsError(args.out)
 if args.stage=='held':
  if not args.freeze or not args.freeze.is_file():raise ValueError('candidate freeze required')
  lock=json.loads(args.freeze.read_text())
  for k,v in lock['files'].items():assert sha(args.freeze.parent/k)==v
 start=time.perf_counter();ps,target,scale,inv=source(args.source);args.out.mkdir();cameras=C['fit_yaw_elevation'] if args.stage=='prepare'else C['held_yaw_elevation']
 rec={'source_id':inv['source_id'] if 'source_id' in inv else C['source_id'],'source_sha256':inv['sha256'],'source_array_sha256':sha(args.source/'private-geometry-arrays.json'),'source_component_sha256':sha(args.source/'private-component-receipt.json'),'views':[]}
 if args.stage=='prepare':
  co=context(ps);save_context(args.out/'coarse-context.npz',co)
  rec['context']={'source_noncue_triangles':sum(len(ps[k-1]['I'])for k in [1,2,3,4,5,10]),'coarse_vertices':sum(len(p['P'])for p in co),'coarse_triangles':sum(len(p['I'])for p in co),'coarse_hash':sha(args.out/'coarse-context.npz'),'labels':[1,2,3,4,5,10]}
 else:rec['candidate_freeze_sha256']=sha(args.freeze)
 for i,(y,e) in enumerate(cameras):
  cam=camera(y,e,target,scale);_,lab,rgb=raster(ps,cam,normal_shade=True);key=f'{i:02d}';m=args.out/(key+'-semantic.png');im=args.out/(key+'-rgb.png');Image.fromarray(lab).save(m);Image.fromarray(rgb).save(im)
  rec['views'].append(dict(camera=cam,label_sha=sha(m),rgb_sha=sha(im),label_path=m.name,rgb_path=im.name))
 rec['seconds']=time.perf_counter()-start;write(args.out/'receipt.json',rec);print(args.stage,'receipt sha',sha(args.out/'receipt.json'),'seconds',rec['seconds'])
if __name__=='__main__':main()
