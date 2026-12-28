"""Held-only evaluation, actual native geometry and original physical context."""
import argparse,json,hashlib,sys,time,resource,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent;cfg=json.loads((ROOT/'config.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def camera_basis(yaw,pitch):
 a,b=np.deg2rad([yaw,pitch]);near=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);right=np.array([np.cos(a),0,-np.sin(a)]);up=np.cross(near,right);return right,up,near
def raster(P,F,o,yaw,pitch,res=None):
 S=cfg['camera']['resolution'] if res is None else res;right,up,near=camera_basis(yaw,pitch);p=P-np.asarray(o['camera_center']);fac=S/o['camera_span']
 xy=np.c_[S/2+(p@right)*fac,S/2-(p@up)*fac];tri=xy[F];mn=np.floor(tri.min(1)).astype(int);mx=np.ceil(tri.max(1)).astype(int);m=np.zeros((S,S),bool)
 for k in np.where((mx[:,0]>=0)&(mn[:,0]<S)&(mx[:,1]>=0)&(mn[:,1]<S))[0]:
  a,b,c=tri[k];x0=max(0,mn[k,0]);x1=min(S-1,mx[k,0]);y0=max(0,mn[k,1]);y1=min(S-1,mx[k,1]);den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
  if abs(den)<1e-10:continue
  X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
  u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den
  m[y0:y1+1,x0:x1+1]|=(u>=-1e-8)&(v>=-1e-8)&(1-u-v>=-1e-8)
 return m
def area(P,F):
 t=P[F];return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
def sample(P,F,n,seed):
 ar=area(P,F);rng=np.random.default_rng(seed);ids=rng.choice(len(F),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,P[F[ids]])
def squared_distance(pts,P,F):
 # Exact triangle point distance for a deterministic sampled surface.
 # For an in-triangle orthogonal projection use squared normal distance;
 # otherwise the nearest point lies on one of the three finite edges.
 T=P[F];a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);den=ee*ff-ef*ef;valid=den>1e-28
 out=[]
 for pp in np.array_split(pts,max(1,(len(pts)+47)//48)):
  w=pp[:,None,:]-a;we=np.einsum('nmi,mi->nm',w,e);wf=np.einsum('nmi,mi->nm',w,f)
  u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(we),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(wf),where=valid)
  inside=valid[None]& (u>=0)&(v>=0)&(u+v<=1)
  residual=w-u[:,:,None]*e-v[:,:,None]*f;dist=np.where(inside,np.einsum('nmi,nmi->nm',residual,residual),np.inf)
  for q,r in [(a,b),(b,c),(c,a)]:
   vec=r-q;vv=np.einsum('mi,mi->m',vec,vec);d=pp[:,None,:]-q;g=np.divide(np.einsum('nmi,mi->nm',d,vec),vv,out=np.zeros(d.shape[:2]),where=vv>1e-28);g=np.clip(g,0,1);d=d-g[:,:,None]*vec;dist=np.minimum(dist,np.einsum('nmi,nmi->nm',d,d))
  out.extend(dist.min(1))
 return np.asarray(out)
def distance(P,F,Q,G,seed,H):
 n=cfg['samples_per_surface'];u=sample(P,F,n,seed);v=sample(Q,G,n,seed+1)
 d=np.r_[squared_distance(u,Q,G),squared_distance(v,P,F)]
 return float(np.sqrt(d.mean())/H),float(np.sqrt(np.quantile(d,.95))/H)
def contact(g,P,F,Q,G):
 ta=P[F];tb=Q[G];lo=np.maximum(ta.min((0,1)),tb.min((0,1)));hi=np.minimum(ta.max((0,1)),tb.max((0,1)))
 if (lo>hi).any():return 0
 a=np.where(((ta.max(1)>=lo)&(ta.min(1)<=hi)).all(1))[0];b=np.where(((tb.max(1)>=lo)&(tb.min(1)<=hi)).all(1))[0]
 return len(g.cross_exact(P,F[a],Q,G[b]))if len(a) and len(b) else 0
def topology(P,F):
 ar=area(P,F);_,ct=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[0,2]]]),1),return_counts=True,axis=0)
 vol=np.einsum('ni,ni->n',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6
 return {'V':len(P),'T':len(F),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'degenerate':int((ar<=1e-12).sum()),'signed_volume':float(vol)}
def native_edit(P,t,d):
 a=np.maximum(0,np.minimum(1,(t-.75)/.25));return (P+(a*a*(3-2*a))[:,None]*np.asarray(d)).astype(np.float32).astype(float)
def main():
 ap=argparse.ArgumentParser()
 for k in ['observations','fit','exports','truth','out','strict-gate']:ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 assert sha(a.strict_gate)=='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8';sys.path.insert(0,str(a.strict_gate.parent));import strict_crossing_gate as g
 packet=json.loads(a.observations.read_text());freeze=json.loads((a.fit/'freeze.json').read_text());export=json.loads((a.exports/'candidate-export-freeze.json').read_text());read=json.loads((a.exports/'candidate-readback.json').read_text());assert freeze['observations_sha256']==sha(a.observations) and export['fit_freeze_sha256']==sha(a.fit/'freeze.json') and read['input_sha256']==sha(a.exports/'candidate-export-freeze.json')
 assert all(sha(a.exports/e['glb'])==e['sha256'] for e in export['exports'])
 assert all(r['P_I_UV_exact'] for r in read['rows'])
 for r in freeze['rows']:assert sha(a.fit/f'{r["id"]}-{r["arm"]}.npz')==r['npz_sha256']
 obs={r['id']:r for r in packet['locks']};native={id:np.load(a.truth/f'{id}-native.npz')for id in obs}
 geom={};rows={};vis={}
 for k,(id,o)in enumerate(obs.items()):
  n=native[id];P=n['P'];F=n['F'];E=native_edit(P,n['t'],o['edit_vector']);nat=(P,E,F,n['UV'],n['t'])
  geom[id]={'A':nat};H=o['H'];s0=cfg['sampling_seed']+k*100
  root=int(n['root']);tip=int(n['tip'])
  for arm in ['B','C']:
   z=np.load(a.fit/f'{id}-{arm}.npz');geom[id][arm]=(z['rest'],z['edited'],z['F'],z['UV'],z['t'])
  # A is an evaluator-only oracle. Masks for both A and candidates are true
  # geometry rendered at the exact same predeclared eight cameras.
  nm=[[raster(pp,F,o,*p)for p in cfg['camera']['poses']]for pp in [P,E]]
  for arm,(p,e,f,uv,t)in geom[id].items():
   x={'rest':{},'edit':{}};truth_end=E[tip]
   for j,(Q,ref,phase)in enumerate([(p,P,'rest'),(e,E,'edit')]):
    rms,p95=distance(Q,f,ref,F,s0+j*17,H)
    mr=[]
    for pose,tr in zip(cfg['camera']['poses'],nm[j]):
     pr=raster(Q,f,o,*pose);ii=(pr&tr).sum();uu=(pr|tr).sum();assert uu>0
     border=lambda m:int(m[0].sum()+m[-1].sum()+m[:,0].sum()+m[:,-1].sum())
     mr.append({'pose':pose,'source_pixels':int(tr.sum()),'predicted_pixels':int(pr.sum()),'iou':float(ii/uu),'source_border':border(tr),'predicted_border':border(pr)})
    x[phase]={'surface_rms_H':rms,'surface_p95_H':p95,'mean_iou':float(np.mean([r['iou']for r in mr])),'min_iou':float(min(r['iou']for r in mr)),'views':mr,'topology':topology(Q,f),'self_pairs':len(g.exact(Q,f,np.ones(len(f),bool)))}
   if arm=='A':rr=n['R'];jj=[0,6,3,9];cand_r=rr;roots=root;tips=tip
   elif arm=='B':jj=[0,6];rr=n['R'];cand_r=np.arange(1,len(p)-1).reshape(o['N'],2);roots=0;tips=len(p)-1
   else:jj=[0,6,3,9];rr=n['R'];cand_r=np.arange(1,len(p)-1).reshape(o['N'],12);roots=0;tips=len(p)-1
   if arm=='B':sel=[0,1]
   else:sel=jj
   ix=n['hidden'];err=np.linalg.norm(p[cand_r[ix][:,sel]]-P[rr[ix][:,jj]],axis=-1)/H
   x['withheld_control_landmark_rms_H']=float(np.sqrt((err**2).mean()));x['withheld_landmarks']=int(err.size)
   x['target_tip_error_H']=float(np.linalg.norm(e[tips]-truth_end)/H);x['root_rest_error_H']=float(np.linalg.norm(p[roots]-P[root])/H);x['protected_proximal_edit_error_H']=float(np.max(np.linalg.norm(e[t<=.75]-p[t<=.75],axis=1))/H)
   x['edited_vertices']=int(np.any(p!=e,axis=1).sum());x['native_triangle_cap']=o['native_triangle_cap'];rows[id+'/'+arm]=x
  print(id,[(arm,round(rows[id+'/'+arm]['rest']['mean_iou'],4),round(rows[id+'/'+arm]['rest']['surface_rms_H'],5))for arm in ['A','B','C']],flush=True)
 # Actual whole source context, compare only selected subjects, other
 # original source physical parts frozen. Contacts between selected locks
 # counted once; unrelated existing source interactions excluded.
 ctx={}
 for role in ['Willow','Manju']:
  data=np.load(a.truth/f'{role}-context.npz');tr=json.loads((a.truth/f'{role}-receipt.json').read_text());names={x['name']:x for x in tr['context']};ns=[id for id,o in obs.items()if o['role']==role];selected={obs[id]['native_name']:id for id in ns}
  for arm in ['A','B','C']:
   for phase,j in [('rest',0),('edit',1)]:
    cc=[]
    for i,id in enumerate(ns):
     o=obs[id];p,e,f,uv,t=geom[id][arm];P=[p,e][j];root_n=int(native[id]['root'])if arm=='A'else 0
     rd={'head':float('inf'),'other_hair':float('inf')}
     for name,record in names.items():
      if name==o['native_name']:continue
      if name in selected:
       sid=selected[name]
       qq=geom[sid][arm];Q=qq[j];G=qq[2];dup=ns.index(sid)<i
      else:Q=data[record['key']+'_P'];G=data[record['key']+'_F'];dup=False
      kind='head'if record['kind']=='head'else'other_hair'
      # Root proximity to physical context is a separate continuous metric;
      # no attachment called safe solely from strict intersection count.
      if np.linalg.norm(np.maximum(np.maximum(Q.min(0)-P[root_n],P[root_n]-Q.max(0)),0))<=rd[kind]*o['H']:
       d=np.sqrt(squared_distance(P[root_n:root_n+1],Q,G)[0])/o['H'];rd[kind]=min(rd[kind],float(d))
      if dup:continue
      n=contact(g,P,f,Q,G)
      if n:cc.append({'first':id,'other':name,'kind':kind,'count':n})
     rows[id+'/'+arm][phase]['root_proximity_H']=rd
    ctx[f'{role}/{arm}/{phase}']=cc;print('contact',role,arm,phase,sum(r['count']for r in cc),flush=True)
 # Relative introduced categories and increase, separate exact native
 # counts; pair identities cannot be equated across different topology.
 for role in ['Willow','Manju']:
  for phase in ['rest','edit']:
   base={(x['first'],x['other'],x['kind']):x['count']for x in ctx[f'{role}/A/{phase}']}
   for arm in ['B','C']:
    q={(x['first'],x['other'],x['kind']):x['count']for x in ctx[f'{role}/{arm}/{phase}']}
    delta=[{'first':k[0],'other':k[1],'kind':k[2],'native_count':base.get(k,0),'candidate_count':q.get(k,0),'delta':q.get(k,0)-base.get(k,0)}for k in sorted(set(q)|set(base))if q.get(k,0)!=base.get(k,0)]
    ctx[f'{role}/{arm}/{phase}/delta']=delta
 t=cfg['thresholds'];gates=[]
 def gate(label,ok,values=None):gates.append({'gate':label,'pass':bool(ok),'values':values})
 for role in ['Willow','Manju']:
  ids=[id for id,o in obs.items()if o['role']==role];v=[rows[id+'/C']['rest']['mean_iou']for id in ids]
  gate(f'{role} rest mean held IoU',np.mean(v)>=t['mean_iou_role'],float(np.mean(v)))
  for phase in ['rest','edit']:
   delta=ctx[f'{role}/C/{phase}/delta'];head=[z for z in delta if z['kind']=='head' and z['delta']>0];new=[z for z in delta if z['kind']=='other_hair' and z['native_count']==0 and z['candidate_count']>0]
   gate(f'{role} {phase} zero increased selected-head strict pairs',not head,head);gate(f'{role} {phase} zero new interclump semantic categories',not new,new)
 for id,o in obs.items():
  c=rows[id+'/C'];na=rows[id+'/A'];gate(id+' rest mean IoU',c['rest']['mean_iou']>=t['mean_iou_lock'],c['rest']['mean_iou']);gate(id+' rest RMS/H',c['rest']['surface_rms_H']<=t['rms_H'],c['rest']['surface_rms_H']);gate(id+' edit RMS/H',c['edit']['surface_rms_H']<=t['edited_rms_H'],c['edit']['surface_rms_H'])
  gate(id+' tip & protected proximal edit',c['target_tip_error_H']<=t['tip_error_H'] and c['root_rest_error_H']<=t['proximal_edit_H'] and c['protected_proximal_edit_error_H']<=t['proximal_edit_H'],[c[k]for k in ['target_tip_error_H','root_rest_error_H','protected_proximal_edit_error_H']])
  for phase in ['rest','edit']:
   p=c[phase];z=p['topology'];gate(id+' '+phase+' closed/finite/topology/triangle cap',not(z['boundary'] or z['nonmanifold'] or z['degenerate'])and z['T']<=o['native_triangle_cap'],z);gate(id+' '+phase+' no increased self strict pairs',p['self_pairs']<=na[phase]['self_pairs'],[na[phase]['self_pairs'],p['self_pairs']])
 gate('no clipped source or candidate validated raster',all(v['source_border']==0 and v['predicted_border']==0 for x in rows.values()for phase in ['rest','edit']for v in x[phase]['views']))
 rec={'schema':'q3.e9.phase1.result.v1','protocol_sha256':sha(ROOT/'protocol.md'),'config_sha256':sha(ROOT/'config.json'),'fit_freeze_sha256':sha(a.fit/'freeze.json'),'actual_export_freeze_sha256':sha(a.exports/'candidate-export-freeze.json'),'candidate_standard_readback_sha256':sha(a.exports/'candidate-readback.json'),'observations_sha256':sha(a.observations),'native_truth_receipt_sha256':{r:sha(a.truth/f'{r}-receipt.json')for r in ['Willow','Manju']},'actual_strict_gate_sha256':sha(a.strict_gate),'rows':rows,'selected_context_contacts':ctx,'gates':gates,'pass_count':sum(r['pass']for r in gates),'gate_count':len(gates),'elapsed_s':time.monotonic()-start,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'Actual native mesh representation conversion, eight input sections only. Known native evaluation, source WIP art, static geometry, prescribed edit not independent art. No new source download, no rigged donor.'}
 out=a.out/'result.json';out.write_text(json.dumps(rec,indent=2)+'\n');print('ACTUAL RESULT',rec['pass_count'],rec['gate_count'],sha(out),'time',rec['elapsed_s'],flush=True)
if __name__=='__main__':main()
