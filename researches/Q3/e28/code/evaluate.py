"""Frozen actual source-only evaluator: native held views, exact sampled source geometry, visible IDs/actual context."""
from pathlib import Path
import os
import json,hashlib,time,sys,math,collections
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,binary_dilation,distance_transform_edt
from scipy.spatial import ConvexHull,cKDTree
D=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay;from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();start=time.monotonic()
for s in (D/'candidate-freeze.sha256').read_text().splitlines():h,p=s.split('  ',1);assert sha(D/p)==h,p
C=json.load(open(D/'train/packet.json'));IDS=C['source_group'];S=C['size'];ctr=np.array(C['center_m']);span=C['span_m'];px=C['metric_pixel_size_m'];raw=np.load(D/'evaluator-private/actual-source-and-context.npz');ctxr=json.load(open(D/'evaluator-private/context-roster.json'));truth={i:(raw[f'p{i}'],raw[f'f{i}'])for i in IDS};context={f'hairMass{int(k)}':(raw[f'p{k}'],raw[f'f{k}'])for k in ctxr['native_other_hair_mass_ids']};context.update({f'part:{z["part"]}':(raw[f'cp{z["key"]}'],raw[f'cf{z["key"]}'])for z in ctxr['native_other_parts']});E=D/'evaluation-private';E.mkdir(exist_ok=True);models={'source':truth};F0=None
for k in 'AB':
 g=PosedGLB(D/f'candidate-private/{k}.glb');a=np.load(D/f'candidate-private/{k}-geometry.npz');F=a['F'];assert F.shape==(480,3);d={}
 for i,p in zip(IDS,g.parts()):
  assert p.name==f'{k} reconstructed lock {i}/0' and np.array_equal(p.points,a[f'P{i}'].astype('f4'))and np.array_equal(p.triangles,F);d[i]=(p.points,p.triangles)
 assert len(d)==4;models[k]=d

def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
def geometry_top(p,f):
 e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);E,iv,ct=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True);sg=np.bincount(iv,weights=np.where(e[:,0]<e[:,1],1,-1));ar=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1);vol=float(np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])).sum()/6)
 return {'V':len(p),'T':len(f),'Euler':len(p)-len(E)+len(f),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'bad_winding':int(((ct==2)&(sg!=0)).sum()),'degenerate':int((ar<1e-12).sum()),'signed_volume_mm3':vol*1e9}
def strict(p,f,q,g):
 a=p[f];b=q[g];lo,hi=a.min(1),a.max(1);ll,hh=b.min(1),b.max(1);m=((hi>=ll.min(0))&(lo<=hh.max(0))).all(1);n=((hh>=lo.min(0))&(ll<=hi.max(0))).all(1)
 if not m.any()or not n.any():return np.empty((0,2),int)
 return cross_exact(p,f,q,g,selected_a=m,selected_b=n)
def physical(model):
 r={};s=set();ctx={};cp=0;selfall=0
 for i,(p,f)in model.items():
  top=geometry_top(p,f);se=len(exact(p,f,np.ones(len(f),bool)));r[str(i)]={'topology':top,'strict_self_pairs':se};selfall+=se
  for j,(q,g)in model.items():
   if j<=i:continue
   a=strict(p,f,q,g);s.update((i,j,int(x),int(y))for x,y in a)
  for label,(q,g)in context.items():
   if not len(g):continue
   a=strict(p,f,q,g)
   if len(a):ctx[f'{i}|{label}']=len(a);cp+=len(a)
 return {'member_physical':r,'strict_self_total':selfall,'strict_internal_total':len(s),'strict_internal_pairs_by_owner':{f'{k[0]}-{k[1]}':v for k,v in collections.Counter(x[:2]for x in s).items()},'strict_context_total':cp,'strict_context_families':ctx},s

def sample(P,F,rng,n=500):
 t=P[F];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(c,axis=1);N=c/np.maximum(ar[:,None],1e-30);ix=rng.choice(len(t),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));w=rng.random(n);b=np.c_[1-u,u*(1-w),u*w];return np.einsum('ni,nij->nj',b,t[ix]),N[ix]
def dist_vec(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;ok=den>1e-28;u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=ok);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=ok);inside=ok&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;d=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;w0=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',w0,h),norm,out=np.zeros_like(norm),where=norm>1e-28);w0-=np.clip(g,0,1)[:,None]*h;d=np.minimum(d,np.einsum('ij,ij->i',w0,w0))
 return d
def near(q,qn,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[];ang=[];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 for x,nn,ix in zip(q,qn,ij):
  ix=np.atleast_1d(ix);d=math.sqrt(dist_vec(x,t[ix]).min());ids=np.asarray(tree.query_ball_point(x,d+rad+1e-12));dd=dist_vec(x,t[ids]);j=dd.argmin();out.append(math.sqrt(dd[j]));ang.append(float(np.degrees(np.arccos(np.clip(n[ids[j]]@nn,-1,1)))))
 return np.array(out)*1000,np.array(ang)
def surface(a,b,seed):
 rng=np.random.default_rng(seed);x,n=sample(*a,rng);y,m=sample(*b,rng);u,un=near(x,n,*b);v,vn=near(y,m,*a);return {'source_to_candidate_RMS_mm':float(np.sqrt(np.mean(u*u))),'candidate_to_source_RMS_mm':float(np.sqrt(np.mean(v*v))),'bidirectional_RMS_mm':float(np.sqrt(np.mean(np.r_[u,v]**2))),'source_to_candidate_p95_mm':float(np.quantile(u,.95)),'mean_geometric_normal_angle_deg':float(np.mean(np.r_[un,vn])),'samples_per_direction':500}
def section(P,F,y):
 t=P[F];z=t[:,:,1]-y;seg=[]
 for i in np.flatnonzero((z.min(1)<0)&(z.max(1)>0)):
  pts=[]
  for a,b in [(0,1),(1,2),(2,0)]:
   if z[i,a]*z[i,b]<0:pts.append(t[i,a]+(t[i,b]-t[i,a])*(-z[i,a]/(z[i,b]-z[i,a])))
  if len(pts)==2:seg.append(pts)
 if not seg:return None
 raw=np.asarray(seg).reshape(-1,3);_,ii,rv=np.unique(np.rint(raw/1e-6),axis=0,return_index=True,return_inverse=True);p=raw[ii];e=rv.reshape(-1,2);adj=collections.defaultdict(list)
 for a,b in e:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
 if any(len(a)!=2 for a in adj.values()):return None
 loop=[min(adj)]
 for _ in range(len(adj)):
  n=next((v for v in adj[loop[-1]]if len(loop)==1 or v!=loop[-2]),None)
  if n is None:return None
  if n==loop[0]:break
  if n in loop:return None
  loop.append(n)
 if len(loop)!=len(adj):return None
 q=p[loop][:,[0,2]];t=np.roll(q,-1,axis=0);z=q[:,0]*t[:,1]-t[:,0]*q[:,1];A=z.sum()
 if abs(A)<1e-13:return None
 return ((q+t)*z[:,None]).sum(0)/(3*A)
def phase(model):
 obs=json.load(open(D/'source-observed-phase.json'));r0,r1=obs['common_row_minmax'];rows=np.linspace(r0+.04*(r1-r0),r1-.04*(r1-r0),32);Y=ctr[1]-(rows+.5-S/2)*px;val=[];skipped=0;per={str(i):[]for i in IDS};limit=obs['threshold_mm']/1000
 for y in Y:
  p=[section(*truth[k],y)for k in IDS];q=[section(*model[k],y)for k in IDS]
  if any(v is None for v in p+q):skipped+=1;continue
  p=np.array(p);q=np.array(q);p-=p.mean(0);q-=q.mean(0);v=np.linalg.norm(p,axis=1)>=limit;w=np.linalg.norm(q,axis=1)>=limit;ang=np.degrees(abs((np.arctan2(p[:,1],p[:,0])-np.arctan2(q[:,1],q[:,0])+np.pi)%(2*np.pi)-np.pi));
  for j,k in enumerate(IDS):
   if v[j]and w[j]:val.append(float(ang[j]));per[str(k)].append(float(ang[j]))
 return {'qualified_member_station_count':len(val),'total_member_station_count':32*4,'qualified_fraction':len(val)/(32*4),'mean_wrapped_error_deg':float(np.mean(val))if val else None,'closed_all_member_skipped_stations':skipped,'per_member':{k:{'count':len(v),'mean_deg':float(np.mean(v))if len(v)else None}for k,v in per.items()},'scope':'True source/candidate area-centroid relative group phase; no claim full-turn or actual interbraid.'}
def arr(model):
 P=[];F=[];o=[];off=0
 for k,(p,f)in model.items():P.append(p);F.append(f+off);o.extend([k]*len(f));off+=len(p)
 return np.vstack(P),np.vstack(F),np.array(o)
def raster_model(model,c):
 P,F,o=arr(model);h,_,_=raster(c(P),F,c.size,False);own=np.zeros(c.size,int);q=h>=0;own[q]=o[h[q]];return own,P,F,h
# Evaluator context only, source other hair/native nonhair part retained. All actual context triangles same in both.
CP=[];CF=[];off=0
for k,(p,f)in context.items():
 CP.append(p);CF.append(f+off);off+=len(p)
CP=np.vstack(CP);CF=np.vstack(CF)
def context_own(model,c):
 p,f,o=arr(model);h,_,_=raster(c(np.vstack((p,CP))),np.vstack((f,CF+len(p))),c.size,False);v=np.zeros(c.size,int);ma=(h>=0)&(h<len(f));v[ma]=o[h[ma]];return v
palette={2:(88,182,78),4:(40,191,218),6:(161,94,200),29:(218,84,118)}
def gap(s):
 yy,xx=np.where(s);xy=np.c_[xx,yy];hh=xy[ConvexHull(xy).vertices];im=Image.new('1',(s.shape[1],s.shape[0]));ImageDraw.Draw(im).polygon([tuple(map(int,v))for v in hh],fill=1);return binary_erosion(np.asarray(im),iterations=2)&~binary_dilation(s,iterations=2)
def preview(k,j,own,P,F,h,c):
 im=np.full((S,S,3),248,np.uint8)
 for i,col in palette.items():im[own==i]=col
 Image.fromarray(im).save(E/f'{k}-{j}-owner.png');Image.fromarray(clay(P,F,h,c)).save(E/f'{k}-{j}-clay.png');
 # actual native projected triangle edges, same source/mesh point projection. Private wire evidence, no geometry copied to public.
 img=Image.new('RGB',(S,S),'#f6f3ed');d=ImageDraw.Draw(img);p=c(P)
 for f in F:d.line([tuple(p[i,:2])for i in [*f,f[0]]],fill='#636d75',width=1)
 img.save(E/f'{k}-{j}-wire.png')
res={'scope':'Private noncommercial isolated source reference actual Miry four returns. Held cameras source and actual candidate only after checksum freeze. Source raw data private, source-relative context and geometry not fit. Rest only, no true braid or full groom.' ,'source_attribution':C['source_attribution'],'candidate_freeze_sha256':sha(D/'candidate-freeze.sha256'),'source_geometry_sha256':sha(D/'evaluator-private/actual-source-and-context.npz'),'arms':{},'source':{}};strictsets={}
for k,d in models.items():
 p,s=physical(d);strictsets[k]=s
 if k=='source':res['source']['physical']=p;assert p['strict_internal_total']==2312,p['strict_internal_total']
 else:
  rr={str(i):surface(truth[i],d[i],20261229+i)for i in IDS};res['arms'][k]={'physical':p,'per_member_surface':rr,'source_to_candidate_mean_member_RMS_mm':float(np.mean([v['source_to_candidate_RMS_mm']for v in rr.values()])),'bidirectional_mean_member_RMS_mm':float(np.mean([v['bidirectional_RMS_mm']for v in rr.values()])),'native_exact_GLTF_readback':True,'actual_phase':phase(d),'held':[],'source_new_context_families':sorted(set(p['strict_context_families'])-set(res['source']['physical']['strict_context_families']))}
 print(k,'physical',p['strict_self_total'],p['strict_internal_total'],p['strict_context_total'],flush=True)
held=[(135,0),(225,0),(45,0),(315,0),(135,22),(225,-18)]
for i,(yaw,pitch)in enumerate(held):
 c=Camera(ctr,span,yaw,pitch,size=(S,S));src,pp,ff,hh=raster_model(truth,c);sc=context_own(truth,c);source_iso={k:raster(c(truth[k][0]),truth[k][1],c.size,False)[0]>=0 for k in IDS};over=(np.sum([v for v in source_iso.values()],axis=0)>=2)&(src>0);g=gap(src>0);assert (src>0).any();preview('source',i,src,pp,ff,hh,c);srcborder=bool((src[[0,-1],:]>0).any()or(src[:,[0,-1]]>0).any())
 for k in 'AB':
  d=models[k];own,pp,ff,hh=raster_model(d,c);a=context_own(d,c);native_iso={j:raster(c(d[j][0]),d[j][1],c.size,False)[0]>=0 for j in IDS};review={'yaw':yaw,'pitch':pitch,'union_IoU':iou(src>0,own>0),'macro_visible_owner_IoU':float(np.mean([iou(src==j,own==j)for j in IDS])),'visible_owner_IoU':{str(j):iou(src==j,own==j)for j in IDS},'isolated_member_IoU':{str(j):iou(source_iso[j],native_iso[j])for j in IDS},'source_overlap_owner_accuracy':float(((own==src)&over).sum()/max(over.sum(),1)),'source_overlap_pixels':int(over.sum()),'source_gap_pixels':int(g.sum()),'gap_preservation':float((g&(own==0)).sum()/g.sum())if g.any()else None,'full_context_visible_group_IoU':iou(sc>0,a>0),'full_context_macro_visible_owner_IoU':float(np.mean([iou(sc==j,a==j)for j in IDS])),'source_clipped_border':srcborder,'candidate_clipped_border':bool((own[[0,-1],:]>0).any()or(own[:,[0,-1]]>0).any())};res['arms'][k]['held'].append(review);preview(k,i,own,pp,ff,hh,c)
 print('held',yaw,pitch,[(k,round(res['arms'][k]['held'][-1]['union_IoU'],4),round(res['arms'][k]['held'][-1]['macro_visible_owner_IoU'],4))for k in 'AB'],flush=True)
for k,v in res['arms'].items():
 H=v['held'];a=v['physical'];g=[z['gap_preservation']for z in H if z['gap_preservation']is not None];ph=v['actual_phase'];v['held_aggregate']={'mean_union_IoU':float(np.mean([z['union_IoU']for z in H])),'worst_union_IoU':min(z['union_IoU']for z in H),'mean_macro_visible_owner_IoU':float(np.mean([z['macro_visible_owner_IoU']for z in H])),'mean_source_overlap_owner_accuracy':float(np.mean([z['source_overlap_owner_accuracy']for z in H])),'mean_gap_preservation':float(np.mean(g))if g else None,'mean_full_context_visible_group_IoU':float(np.mean([z['full_context_visible_group_IoU']for z in H])),'mean_full_context_macro_owner_IoU':float(np.mean([z['full_context_macro_visible_owner_IoU']for z in H]))};h=v['held_aggregate'];gate={'native_closed_same_budget_zero_self':a['strict_self_total']==0 and all(z['topology']['T']==480 and z['topology']['Euler']==2 and z['topology']['signed_volume_mm3']>0 and not any(z['topology'][k]for k in ['boundary','nonmanifold','bad_winding','degenerate'])for z in a['member_physical'].values()),'unclipped_held_all':all(not z['source_clipped_border']and not z['candidate_clipped_border']for z in H),'held_union':h['mean_union_IoU']>=.80 and h['worst_union_IoU']>=.70,'held_visible_macro':h['mean_macro_visible_owner_IoU']>=.50,'held_overlap_owner_accuracy':h['mean_source_overlap_owner_accuracy']>=.55,'held_gap_preserved':bool(g)and h['mean_gap_preservation']>=.90,'source_member_RMS':v['source_to_candidate_mean_member_RMS_mm']<=4,'phase':ph['qualified_fraction']>=.60 and ph['mean_wrapped_error_deg'] is not None and ph['mean_wrapped_error_deg']<=35,'internal_source_relative_context':a['strict_internal_total']<=2312 and not v['source_new_context_families']};v['gates']={'criteria':gate,'passed':sum(gate.values()),'total':len(gate),'all_pass':all(gate.values())};print(k,v['held_aggregate'],v['source_to_candidate_mean_member_RMS_mm'],v['actual_phase'],v['gates'],flush=True)
a,b=[res['arms'][k]for k in 'AB'];av=a['held_aggregate'];bv=b['held_aggregate'];ap=a['physical'];bp=b['physical'];pa=a['actual_phase']['mean_wrapped_error_deg'];pb=b['actual_phase']['mean_wrapped_error_deg'];cmp={'visible_macro_gain_0p03':bv['mean_macro_visible_owner_IoU']>=av['mean_macro_visible_owner_IoU']+.03,'phase_gain_10pct':pa is not None and pb is not None and pb<=.9*pa,'no_union_regression_over_0p01':bv['mean_union_IoU']>=av['mean_union_IoU']-.01,'no_corresponding_RMS_regression_over_0p5mm':b['source_to_candidate_mean_member_RMS_mm']<=a['source_to_candidate_mean_member_RMS_mm']+.5,'no_physical_regression_vs_A':bp['strict_self_total']<=ap['strict_self_total'] and bp['strict_internal_total']<=ap['strict_internal_total'] and bp['strict_context_total']<=ap['strict_context_total'] and set(bp['strict_context_families'])<=set(ap['strict_context_families']),'B_absolute_all':b['gates']['all_pass']};sa,sb=strictsets['A'],strictsets['B'];res['comparison']={'criteria':cmp,'count':sum(cmp.values()),'total':len(cmp),'all_pass':all(cmp.values()),'actual_equal_topology_A_B_face_ID_pairs_common':len(sa&sb),'A_only_actual_pairs':len(sa-sb),'B_only_actual_pairs':len(sb-sa)};res['wall_seconds']=time.monotonic()-start;(D/'result.json').write_text(json.dumps(res,indent=2));print('comparison',res['comparison'],flush=True)
