"""Private CPU geometry benchmark; imports pinned upstream external modules without vendoring them."""
import argparse,collections,hashlib,importlib.util,json,os,pathlib,subprocess,sys,time,warnings
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
D=pathlib.Path(__file__).resolve().parent
CFG=json.loads((D/'config.json').read_text())
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def save(path,value):pathlib.Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sphere_unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def init(external,qa):
 global HM,HF,CM,TR,STRICT
 sys.path[:0]=[str(external/'deps'),str(external/'hairdeck'),str(qa)]
 import trimesh as TR
 from hairdeck.cards import mesh as HM,frames as HF
 import strict_crossing_gate as STRICT
 spec=importlib.util.spec_from_file_location('original_charm_tmp2mesh',external/'charm/hair_utils/tmp2mesh.py')
 CM=importlib.util.module_from_spec(spec);spec.loader.exec_module(CM)
def weld(P,F):
 u,inv=np.unique(P,axis=0,return_inverse=True);f=inv[F]
 ids=np.unique(f);imap=np.full(len(u),-1,int);imap[ids]=np.arange(len(ids));return u[ids],imap[f]
def part(P,F):
 P,F=weld(P,F);parent=np.arange(len(P))
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for a,b,c in F:parent[root(b)]=root(a);parent[root(c)]=root(a)
 label=np.array([root(i)for i in range(len(P))]);return sorted([weld(P,F[label[F[:,0]]==k])for k in np.unique(label[F[:,0]])],key=lambda x:-len(x[1]))
def combine(parts):
 P=[];F=[];off=0
 for p,f in parts:P.append(p);F.append(f+off);off+=len(p)
 return np.concatenate(P),np.concatenate(F)
def world(P):return np.array(P,float)[:,[0,2,1]]*[1,1,-1]
def source(barbara,lumine,W,O):
 B=json.loads(barbara.read_text());g=next(o for o in B if o['name']=='Body');rec=json.loads((barbara.parent/'private-component-receipt.json').read_text());cs=next(o for o in rec['objects']if o['name']=='Body')['groups'][0]['components'];P=world(g['P']);F=np.array(g['I']);bparts=[weld(P,F[c['triangle_indices']])for c in cs[:11]]
 # Source inventory lists the long curls 2/3; non-optical 11 include caps/ornaments.
 L=json.loads(lumine.read_text());g=next(o for o in L if o['name']=='Body');P=world(g['vertices']);F=np.array(g['triangles'])[np.array(g['triMaterial'])==0];lparts=part(P,F)[:3]
 result={}
 for nm,src,parts,sel,ctx,key in [('Barbara',B,bparts,[2,3],[0,1],'P'),('Lumine',L,lparts,[1,2],[0],'vertices')]:
  face=next(o for o in src if o['name']=='Face');P=world(face[key]);F=np.array(face['I' if key=='P' else 'triangles']);lo,hi=P.min(0),P.max(0);wid=hi[0]-lo[0];anchor=(lo+hi)/2;anchor[1]=hi[1]
  k=W/wid;b=O-k*anchor
  pp=[(k*p+b,f)for p,f in parts];head=(k*P+b,F)
  assert sorted(len(pp[i][1])for i in sel)==sorted(CFG['source_lock_triangles'][nm])
  result[nm]=dict(parts=pp,selected=sel,cap_control=ctx,head=head,k=k,width=wid)
 return result
def section(T,h):
 groups={}
 for a,b in [(0,1),(1,2),(2,0)]:
  u,v=T[:,a],T[:,b];isect=(u[:,1]>=h)!=(v[:,1]>=h);p=u[isect];q=v[isect];x=p+(q-p)*(h-p[:,1:2])/(q[:,1:2]-p[:,1:2])
  for j,vv in zip(np.flatnonzero(isect),x):groups.setdefault(j,[]).append(vv)
 seg=np.array([x for x in groups.values()if len(x)==2]).reshape(-1,2,3);lens=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)
 assert len(seg)and lens.sum()>0
 center=np.average(seg.mean(1),axis=0,weights=lens)
 uniq,idx=np.unique(np.round(seg.reshape(-1,3),9),axis=0,return_inverse=True);adj=[set() for _ in uniq]
 for a,b in idx.reshape(-1,2):
  if a!=b:adj[a].add(b);adj[b].add(a)
 seen=set();counts=[]
 for i in range(len(adj)):
  if i in seen:continue
  s=set();stack=[i]
  while stack:
   j=stack.pop()
   if j in s:continue
   s.add(j);seen.add(j);stack.extend(adj[j]-s)
  counts.append(len(s))
 return center,seg,lens,sum(x>2 for x in counts)
def oracle_seq(P,F):
 T=P[F];lo,hi=T[:,:,1].min(),T[:,:,1].max();hs=np.linspace(hi-.01*(hi-lo),lo+.01*(hi-lo),CFG['sections'])
 info=[section(T,h)for h in hs];c=np.array([x[0]for x in info]);tan=HF.tangents(c);norms=[];wh=[]
 for i,(cen,seg,lens,cs) in enumerate(info):
  X=seg.reshape(-1,3)-cen;X-=np.einsum('ij,j->i',X,tan[i])[:,None]*tan[i]
  _,u=np.linalg.eigh((X.T*np.repeat(lens,2))@X);n=sphere_unit(u[:,-1]-np.dot(u[:,-1],tan[i])*tan[i])
  if i and np.dot(n,norms[-1])<0:n=-n
  elif not i and np.dot(n,cen[:]-np.array([0,cen[1],0]))<0:n=-n
  v=sphere_unit(np.cross(n,tan[i]));w=np.ptp(X@n);t=np.ptp(X@v)
  if w<t: n=v;w,t=t,w
  norms.append(n);wh.append([w,t])
 return np.c_[c,np.array(wh)],np.array(norms),[x[3]for x in info]
def topology(P,F):
 if len(F)==0 or not np.isfinite(P).all():return {'triangles':int(len(F)),'valid':False}
 edges=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e,idx,cnt=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
 nn=np.zeros(len(e),int);np.add.at(nn,idx,np.where(edges[:,0]<edges[:,1],1,-1));areas=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)/2
 return {'vertices':len(P),'triangles':len(F),'boundary_edges':int((cnt==1).sum()),'nonmanifold_edges':int((cnt>2).sum()),'bad_winding':int(((cnt==2)&(nn!=0)).sum()),'degenerate':int((areas<=1e-18).sum()),'valid':True}
def cleaned(P,F,n):
 ring=F//4;same=(ring==ring[:,0:1]).all(1)
 inner=same&(ring[:,0]>0)&(ring[:,0]<n-1)
 old=topology(P,F)
 # same side faces, root and tip caps; exact coincident-index endpoint collapse
 P,F=weld(P,F[~inner]);a=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 P,F=weld(P,F[a>2e-18])
 return P,F,dict(upstream=old,removed_interior_cap_triangles=int(inner.sum()),corrected=topology(P,F))
def arms(seq,nrm,shape):
 sh=0 if shape=='square' else 1
 t=HF.tangents(seq[:,:3]);A=CM.compute_normals(seq[:,:3]);B=HF.bishop(nrm[0],t)
 va,fa=CM.create_mesh_from_template(seq[:,:3],seq[:,3],seq[:,4],shape)
 vb,fb=HM.card_mesh_vf(np.c_[seq,np.repeat(nrm[:1],len(seq),0)],sh)
 vc,fc=HM.mesh_from_normals(seq,nrm,shape)
 return [cleaned(v,f,len(seq))for v,f in [(va,fa),(vb,fb),(vc,fc)]],A,B
def raw_orientation(A,B,truth,good):
 good=good&np.isfinite(truth).all(1)&(np.linalg.norm(truth,axis=1)>.9)
 ang=lambda x:np.degrees(np.arccos(np.clip(np.abs(np.einsum('ij,ij->i',sphere_unit(x[good]),sphere_unit(truth[good]))),0,1)))
 return {'count':int(good.sum()),'A':ang(A).tolist(),'B':ang(B).tolist()}
def section_fit(src,W,O,external,args):
 out={};tracks={}
 for role,r in src.items():
  for i in r['selected']:
   p,f=r['parts'][i];seq,nrm,counts=oracle_seq(p,f)
   vfs,A,B=arms(seq,nrm,'square');key=f'{role}-{i}'
   data=dict(role=role,source_triangles=len(f),sequence_points=len(seq),source_multi_run_sections=int(np.count_nonzero(np.array(counts)>1)),section_run_counts=counts,orientation=raw_orientation(A,B,nrm,seq[:,3]>=CFG['orientation_min_aspect']*seq[:,4]),arms={})
   for kind,(v,fi,audit)in zip('ABC',vfs):
    audit['corrected']['strict_self']=len(STRICT.exact((v-O)/r['k'],fi,np.ones(len(fi),bool)))
    data['arms'][kind]=audit
    tracks[key+kind+'P']=v;tracks[key+kind+'F']=fi
   tracks[key+'seq']=seq;tracks[key+'dirs']=nrm;out[key]=data
 return out,tracks
def official_extract(src,args,external,out_dir):
 result={}
 # Original converter subprocess operates on separately exported full real connected component.
 code="""import json,sys
from hair_utils.mesh2tmp import mesh2hairtemplate
ans,n=mesh2hairtemplate(sys.argv[1]);print('RESULT:'+json.dumps({'count':n,'cards':ans},allow_nan=False))
"""
 for role,r in src.items():
  for i in r['cap_control']+r['selected']:
   p,f=r['parts'][i];key=f'{role}-{i}'
   fn=out_dir/'private-source-component.ply'
   TR.Trimesh(p,f,process=False).export(fn)
   env={**os.environ,'PYTHONPATH':os.pathsep.join([str(external/'deps'),str(external/'charm')]),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
   t0=time.perf_counter()
   try:
    a=subprocess.run([sys.executable,'-B','-c',code,str(fn)],env=env,capture_output=True,text=True,timeout=30)
    line=next((x[7:]for x in a.stdout.splitlines()if x.startswith('RESULT:')),None)
    if a.returncode==0 and line:
     j=json.loads(line);z=dict(status='ok'if j['count']and j['cards']else'empty',extracted_cards=j['count'],station_counts=[len(c['seq'])for c in j['cards']])
    else:
     z=dict(status='exception',error=a.stderr.strip().splitlines()[-1][:300]if a.stderr.strip()else'invalid output')
   except subprocess.TimeoutExpired:z=dict(status='timeout')
   fn.unlink();result[key]=dict(source_triangles=len(f),**z,seconds=time.perf_counter()-t0);print('upstream',key,result[key],flush=True)
 return result
def official_public(ext,O):
 d=ext/'data';z=np.load(d/'test_cards_orig_dirs.npz',allow_pickle=False)
 results={};arrays={}
 for i in CFG['public_rows']:
  cards=json.loads((d/'test_cards_orig'/f'{i:03}.json').read_text());out=[];start,end=z['row_ptr'][i:i+2];assert end-start==len(cards)
  for k,card in enumerate(cards):
   seq=np.array(card['seq']);truth=z['dirs'][z['card_ptr'][start+k]:z['card_ptr'][start+k+1]].copy();assert len(seq)==len(truth)
   good=np.isfinite(truth).all(1);missing=int((~good).sum())
   if np.any((~good)&(np.any(seq[:,3:5]!=0,axis=1))):out.append({'status':'nonzero-section-dir-missing','missing':missing});continue
   # Missing at zero radius does not move vertices.
   filled=truth.copy()
   for j in np.flatnonzero(~good):filled[j]=filled[max(0,j-1)]
   sh=card['shape'];vfs,A,B=arms(seq[:,:5],np.vstack([seq[0,5:8],filled[1:]]),sh)
   # stage C uses actual independent published width field including station zero, not B's root if differ
   vc,fc=HM.mesh_from_normals(seq,filled,sh);vfs[2]=cleaned(vc,fc,len(seq))
   # upstream B uses original card root only; evaluate target directions from released field.
   key=f'R{i:03}-C{k:03}'
   rec={'card':k,'shape':sh,'stations':len(seq),'missing_zero_dir':missing,'orientation':raw_orientation(A,B,truth,good&(seq[:,3]>0)&(seq[:,4]>0)), 'arms':{}}
   for kind,(p,f,t)in zip('ABC',vfs):
    rec['arms'][kind]=t;arrays[key+kind+'P']=p;arrays[key+kind+'F']=f
   out.append(rec)
  results[str(i)]=out
 return results,arrays
def raster(parts,angle,W,O):
 n=CFG['render_size'];scale=CFG['pixels_per_face_width']/W;target=O+W*np.array(CFG['camera_face_width_offset']);yaw,el=np.radians(angle);R=np.array([[np.cos(yaw),0,-np.sin(yaw)],[-np.sin(yaw)*np.sin(el),np.cos(el),-np.cos(yaw)*np.sin(el)],[np.sin(yaw)*np.cos(el),np.sin(el),np.cos(yaw)*np.cos(el)]])
 depth=np.full((n,n),-np.inf);im=np.full((n,n,3),243,np.uint8)
 for p,f,color in parts:
  q=(p-target)@R.T;uv=q[:,:2]*[scale,-scale]+n/2;T=q[f];normal=sphere_unit(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]));normal*=np.where(normal[:,2:]<0,-1,1);sh=.47+.53*np.maximum(normal@sphere_unit(np.array([-.4,.65,.8])),0)
  for j,a in enumerate(f):
   t=uv[a];lo=np.maximum(np.ceil(t.min(0)-.50000001).astype(int),0);hi=np.minimum(np.floor(t.max(0)-.49999999).astype(int),n-1)
   if np.any(lo>hi):continue
   v=t[1]-t[0];w=t[2]-t[0];det=v[0]*w[1]-v[1]*w[0]
   if abs(det)<1e-12:continue
   x=np.arange(lo[0],hi[0]+1)+.5-t[0,0];y=np.arange(lo[1],hi[1]+1)[:,None]+.5-t[0,1]
   b=(x*w[1]-y*w[0])/det;c=(y*v[0]-x*v[1])/det;a0=1-b-c
   z=a0*T[j,0,2]+b*T[j,1,2]+c*T[j,2,2];sl=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
   m=(a0>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(z>depth[sl]);depth[sl][m]=z[m];im[sl][m]=np.round(np.array(color)*sh[j]).astype(np.uint8)
 return depth,im
def rms(p,f,q,g,k,seed):
 def sample(P,F,s):
  rng=np.random.default_rng(s);T=P[F];a=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);I=rng.choice(len(F),CFG['points_per_mesh'],p=a/a.sum());uv=rng.random((len(I),2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1];t=T[I];return t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])
 A=sample(p,f,seed);B=sample(q,g,seed+1);a=cKDTree(B).query(A)[0];b=cKDTree(A).query(B)[0];return float(np.sqrt((np.mean(a*a)+np.mean(b*b))/2)*1000/k)
def image_metrics(a,b,k):
 A=np.isfinite(a);B=np.isfinite(b);inter=A&B;uni=A|B
 if not A.any():return {'iou':None,'fn_fraction':None,'fp_fraction':None,'common':0,'depth_mae_mm':None}
 return dict(iou=float(inter.sum()/uni.sum()),fn_fraction=float((A&~B).sum()/A.sum()),fp_fraction=float((B&~A).sum()/A.sum()),common=int(inter.sum()),depth_mae_mm=float(np.mean(np.abs(a[inter]-b[inter]))*1000/k)if inter.any()else None)
def verify_lock(out,freeze):
 j=json.loads(freeze.read_text());assert all(sha(out/p)==v for p,v in j['files'].items())
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--external',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--barbara',type=pathlib.Path,required=True);p.add_argument('--lumine',type=pathlib.Path,required=True);p.add_argument('--qa',type=pathlib.Path,required=True);args=p.parse_args()
 ext=args.external;out=args.out;init(ext,args.qa);hz=np.load(ext/'data/head_frame_train.npz',allow_pickle=False);W=float(hz['W']);O=hz['O'];src=source(args.barbara,args.lumine,W,O)
 start=time.perf_counter()
 if args.stage=='fit':
  assert not out.exists();out.mkdir()
  fit,arrays=section_fit(src,W,O,ext,args);up=official_extract(src,args,ext,out);pub,parr=official_public(ext,O);arrays.update(parr)
  np.savez_compressed(out/'private-candidates.npz',**arrays)
  save(out/'fit.json',{'actual':fit,'original_charm_extraction':up,'public':pub,'seconds':time.perf_counter()-start,'W':W})
  save(out/'freeze.json',{'files':{x:sha(out/x)for x in ['private-candidates.npz','fit.json']},'prereg_sha256':sha(D/'prereg.sha256'),'held_not_rendered':True})
  print('freeze',sha(out/'freeze.json'),flush=True)
 else:
  verify_lock(out,out/'freeze.json');assert not (out/'evaluation.json').exists()
  data=np.load(out/'private-candidates.npz',allow_pickle=False);fit=json.loads((out/'fit.json').read_text());results={}
  font=ImageFont.truetype('DejaVuSans.ttf',13);board=Image.new('RGB',(6*160,6*185+48),(247,247,246));dr=ImageDraw.Draw(board)
  dr.text((8,5),'Known real HJT geometry: only the two long separated curls replaced; original caps/other hair unchanged',font=font,fill='black')
  dr.text((8,23),'Actual independent camera raster; source | CHARM frame | HairDeck frame (same oracle sections)',font=font,fill='black')
  for ix,(role,r) in enumerate(src.items()):
   R={};sel=r['selected']
   sourceparts=[r['parts'][i]for i in sel]
   for i,(p,f)in zip(sel,sourceparts):
    key=f'{role}-{i}';entry={}
    for kind in 'ABC':
     q,g=data[key+kind+'P'],data[key+kind+'F'];metrics=[];P=(p,f,[206,177,120]);Q=(q,g,[206,177,120])
     for angle in CFG['camera_deg']:
      a,_=raster([P],angle,W,O);b,_=raster([Q],angle,W,O);metrics.append(image_metrics(a,b,r['k']))
     entry[kind]={'sampled_symmetric_rms_mm':rms(p,f,q,g,r['k'],CFG['seeds']+i),'held':metrics,'mean_iou':float(np.mean([v['iou']for v in metrics])),'mean_common_depth_mae_mm':float(np.mean([v['depth_mae_mm']for v in metrics if v['depth_mae_mm']is not None])) if any(v['depth_mae_mm']is not None for v in metrics)else None}
    R[key]=entry
   for j,ang in enumerate(CFG['camera_deg']):
    # Original immutable context surrounding candidate curls.
    base=[(*r['head'],[220,185,163])]+[(*p,[206,177,120])for i,p in enumerate(r['parts'])if i not in sel]
    srcparts=base+[(*r['parts'][i],[206,177,120])for i in sel]
    parts=[srcparts]+[base+[(data[f'{role}-{i}{a}P'],data[f'{role}-{i}{a}F'],[206,177,120])for i in sel]for a in 'AB']
    for k,pp in enumerate(parts):
     _,img=raster(pp,ang,W,O);im=Image.fromarray(img).resize((158,158));x=j*160;y=48+(ix*3+k)*185
     board.paste(im,(x,y+22));dr.text((x+3,y+3),f'{role} {["Source","CHARM","HairDeck"][k]} {ang[0]}/{ang[1]}',font=font,fill='black')
   results[role]=R
  board.save(out/'actual-held-role-comparison.jpg',quality=91)
  save(out/'evaluation.json',{'source_only_held_raster':True,'fit_freeze_sha256':sha(out/'freeze.json'),'source_results':results,'seconds':time.perf_counter()-start,'figure_sha256':sha(out/'actual-held-role-comparison.jpg')})
  print('evaluation',sha(out/'evaluation.json'),flush=True)
if __name__=='__main__':main()
