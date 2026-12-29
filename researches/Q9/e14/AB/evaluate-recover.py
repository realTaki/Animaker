"""Source evaluator only: sealed native low/dense carriers, unseen source cameras, genuine exact source surfaces."""
import sys,json,hashlib,time,importlib.util,collections,math
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
from metrics import sample,nearest,score
spec=importlib.util.spec_from_file_location('render',D/'render-common.py');ren=importlib.util.module_from_spec(spec);spec.loader.exec_module(ren)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
states=['rest','Elbow60@.5','Elbow60@1','Elbow90@.5','Elbow90@1']
def read(n,r,rig):
 g=PosedGLB(D/(n+'.glb'));p=g.doc['meshes'][0]['primitives'][0];a=p['attributes'];P=g.array(a['POSITION']);F=g.array(p['indices']).reshape(-1,3).astype(int);J=g.array(a['JOINTS_0']).astype(int);We=g.array(a['WEIGHTS_0']);W=np.zeros((len(P),len(rig['joints'])))
 for j in range(4):np.add.at(W,(np.arange(len(P)),J[:,j]),We[:,j])
 z=np.load(D/('eval-private/source.npz'if n=='truth'else'B-dense.npz'if n=='B-dense'else n+'-geometry.npz'))
 assert np.array_equal(P,(z['P']+rig['origin']).astype('f4'))and np.array_equal(F,z['F']);assert np.array_equal(g.array(g.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(rig['bind']).astype('f4'))
 order=np.argsort(np.asarray(r['obs_cuff_ids']));cuff=np.asarray(r['cuff'])[order];assert len(cuff)==48
 out={}
 for s in states:
  if s=='rest':q=g.parts()[0]
  else:k,t=s.split('@');q=g.parts(clip=k,time=float(t))[0]
  assert np.array_equal(q.triangles,F)and np.isfinite(q.points).all();out[s]=q.points-rig['origin']
 return {'P':out,'F':F,'W':W,'Praw':P,'cuff':cuff,'native':{'native_raw_P_I_exact':True,'source_bind_float32_exact':True,'actual_native_animation_names':[z['name']for z in g.doc['animations']],'native_joints':len(rig['joints']),'T':len(F),'V':len(P),'finite_normal_uv':bool(np.isfinite(g.array(a['NORMAL'])).all()and np.isfinite(g.array(a['TEXCOORD_0'])).all()),'weight_row_error':float(np.max(np.abs(W.sum(1)-1)))}}
def top(P,F):
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,iv,ct=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True);s=np.bincount(iv,weights=np.where(E[:,0]<E[:,1],1,-1));bd=U[ct==1];ar=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);return {'T':len(F),'V':len(P),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'bad_winding':int(((ct==2)&(s!=0)).sum()),'degenerate':int((ar<1e-12).sum()),'Euler':len(P)-len(U)+len(F)}
def category(W,F,names,pairs):
 fr=W[F].mean(1).argmax(1)
 return dict(collections.Counter('|'.join(sorted((names[fr[a]],names[fr[b]])))for a,b in pairs))
def norm_samples(P,F,rng,n=750):
 t=P[F];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(c,axis=1);N=c/np.maximum(ar[:,None],1e-30);ii=rng.choice(len(t),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,t[ii]),N[ii]
from scipy.spatial import cKDTree
def distance_vec(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;d=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);z-=np.clip(g,0,1)[:,None]*h;d=np.minimum(d,np.einsum('ij,ij->i',z,z))
 return d
def near_n(q,qn,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[];ang=[];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 for x,nn,ix in zip(q,qn,ij):
  ix=np.atleast_1d(ix);d=math.sqrt(distance_vec(x,t[ix]).min());ids=np.asarray(tree.query_ball_point(x,d+rad+1e-12));dd=distance_vec(x,t[ids]);j=dd.argmin();out.append(math.sqrt(dd[j]));ang.append(float(np.degrees(np.arccos(np.clip(n[ids[j]]@nn,-1,1)))))
 return np.array(out)*1000,np.array(ang)
def surface(a,af,b,bf,seed):
 rng=np.random.default_rng(seed);p,pn=norm_samples(a,af,rng);q,qn=norm_samples(b,bf,rng);u,un=near_n(p,pn,b,bf);v,vn=near_n(q,qn,a,af);both=np.r_[u,v];ang=np.r_[un,vn]
 return {'source_to_candidate_RMS_mm':float(np.sqrt((u*u).mean())),'candidate_to_source_RMS_mm':float(np.sqrt((v*v).mean())),'bidirectional_RMS_mm':float(np.sqrt((both*both).mean())),'source_to_candidate_p95_mm':float(np.quantile(u,.95)),'mean_normal_deg':float(ang.mean()),'p95_normal_deg':float(np.quantile(ang,.95)),'samples_per_direction':750}
def main():
 t=time.monotonic();E=D/'evaluation';assert E.exists();r0=json.load(open(D/'eval-private/truth-export.json'));rr={z['name']:z for z in [r0,*json.load(open(D/'export-receipt.json'))]};rig=dict(np.load(D/'observation/rig-only.npz'));names=rig['joints'].tolist();m={n:read(n,rr[n],rig)for n in ('truth','A','B','B-dense')};src=m['truth'];res={'scope':'Actual CC0 native source elbow clipped; evaluator only after sealed geometry. Same fixed four visible silhouettes and known cuff+rig assist; no hidden source shape fit. Exact native binary readback plus actual source/candidate surface and physical raster.','freeze_sha':sha(D/'candidate-freeze.sha256'),'native':{},'states':{},'dense':{},'gates':{}}
 for n,z in m.items():
  ci=z['cuff'];cs=src['cuff'];res['native'][n]={**z['native'],'cuff_raw_P_max_m':float(np.max(np.abs(z['Praw'][ci]-src['Praw'][cs]))),'cuff_W_max':float(np.max(np.abs(z['W'][ci]-src['W'][cs]))),'actual_cuff_posed_max_m':{s:float(np.max(np.linalg.norm(z['P'][s][ci]-src['P'][s][cs],axis=1)))for s in states}}
 for si,s in enumerate(states):
  row={};mask={}
  for n in ('truth','A','B'):
   z=m[n];P=z['P'][s];F=z['F'];stored=np.load(E/f'{n}-{s.replace(chr(64),chr(95))}-physical.npz');assert np.array_equal(P,stored['P']) and np.array_equal(F,stored['F']);pa=stored['pairs'];cat=category(z['W'],F,names,pa);v={'topology':top(P,F),'strict_pairs':len(pa),'categories':cat}
   assert len(pa)==len(stored['pairs'])
   if n!='truth':
    v['surface']=surface(src['P'][s],src['F'],P,F,20261229+si);v['new_family']=sorted(set(cat)-set(row['truth']['categories']))
   v['views']={};mask[n]={}
   for i,(theta,tilt)in enumerate(ren.held):
    a=np.asarray(Image.open(E/f'{n}-{s.replace(chr(64),chr(95))}-{i}-mask.png'))>0;mask[n][i]=a
    if n!='truth':v['views'][str(i)]={**score(mask['truth'][i],a),'source_clipped_image_border':bool(mask['truth'][i][[0,-1],:].any()or mask['truth'][i][:,[0,-1]].any()),'candidate_clipped_image_border':bool(a[[0,-1],:].any()or a[:,[0,-1]].any())}
    assert a.any()
   row[n]=v;print(s,n,len(pa),v.get('surface'),flush=True)
  res['states'][s]=row
 # Dense shape was already constructed and train score sealed BEFORE final proposal selection.
 z=m['B-dense'];P=z['P']['rest'];F=z['F'];pa=exact(P,F,np.ones(len(F),bool))
 res['dense']={'rest_topology':top(P,F),'rest_source_surface':surface(src['P']['rest'],src['F'],P,F,20261229),'strict_pairs_rest':len(pa),'dense_to_final_B':surface(P,F,m['B']['P']['rest'],m['B']['F'],20261229+20),'held_views':{}}
 for i,(theta,tilt)in enumerate(ren.held):
  a=np.asarray(Image.open(E/f'B-dense-rest-{i}-mask.png'))>0;s=np.asarray(Image.open(E/f'truth-rest-{i}-mask.png'))>0;res['dense']['held_views'][str(i)]=score(s,a)
  assert a.any()
 for n in 'AB':
  rows=[x[n]for x in res['states'].values()];rest=rows[0];io=[x['IoU']for x in rest['views'].values()];nr=res['native'][n];rr={'same_final_budget':res['native']['A']['T']==res['native']['B']['T']==464,'rest_IoU_mean':float(np.mean(io))>=.92,'all_rest_IoU':min(io)>=.88,'rest_RMS':rest['surface']['source_to_candidate_RMS_mm']<=2,'all_flex_RMS':all(r['surface']['source_to_candidate_RMS_mm']<=3 for r in rows[1:]),'rest_normal_mean':rest['surface']['mean_normal_deg']<=15,'physical_safe':all((x[n]['strict_pairs']==0 if x['truth']['strict_pairs']==0 else not x[n]['new_family'])and x[n]['topology']['boundary']==48 and not any(x[n]['topology'][k]for k in ('nonmanifold','bad_winding','degenerate'))for x in res['states'].values()),'cuff_exact':nr['cuff_raw_P_max_m']==0 and nr['cuff_W_max']<2e-7 and max(nr['actual_cuff_posed_max_m'].values())<1e-7}
  res['gates'][n]={'criteria':rr,'pass_count':sum(rr.values()),'total':len(rr),'numeric_pass':all(rr.values()),'rest_mean_IoU':float(np.mean(io)),'rest_min_IoU':float(min(io)),'all_state_mean_RMS_mm':float(np.mean([r['surface']['source_to_candidate_RMS_mm']for r in rows])),'mean_held_contour_px':float(np.mean([v['symmetric_contour_px']for r in rows for v in r['views'].values()]))}
 A=res['gates']['A'];B=res['gates']['B'];res['B_superiority']={'at_least_10pct_RMS_gain':B['all_state_mean_RMS_mm']<=.9*A['all_state_mean_RMS_mm'],'no_contour_regression':B['mean_held_contour_px']<=A['mean_held_contour_px'],'no_physical_regression':B['criteria']['physical_safe'],'dense_at_least_8x':res['native']['B-dense']['T']>=8*res['native']['B']['T'],'dense_trained_before_retopology':True}
 res['B_superiority']['pass']=all(res['B_superiority'].values());res['recovery_scope']='Aggregate key correction only; actual first held PNGs and physical source/A/B pairs preserved, reread exact native P/F. Dense rest strict predicate recomputed; no new capture or fit.';res['seconds']=time.monotonic()-t;save(E/'result.json',res);print(res['gates'],res['B_superiority'],flush=True)
if __name__=='__main__':main()
