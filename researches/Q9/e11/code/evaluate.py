"""One held readback of sealed actual known source and independently authored native body candidates."""
import argparse,json,importlib.util,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from common import C,ROOT,sha,dump,unit,Raster,project,norms,region_ids,point_to_segment,skin_points,visual
from design import topology
from source_private import source_assets,actual_pose

def loadGate(p):
 assert sha(p)==C['strict_gate_sha256']
 f=importlib.util.spec_from_file_location('strict',p);m=importlib.util.module_from_spec(f);f.loader.exec_module(m);return m
def sample(P,F,n,seed,reg=None,A=None):
 g=np.random.default_rng(seed);T=P[F];ar=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);assert ar.sum()>0
 p=ar/ar.sum();ids=[];bary=[];left=n;iterations=0
 while left and iterations<30:
  iterations+=1;num=left if reg is None else max(left*4,20000)
  k=g.choice(len(F),num,p=p);u=g.random(num);v=g.random(num);swap=u+v>1;u[swap]=1-u[swap];v[swap]=1-v[swap];b=np.c_[1-u-v,u,v]
  if reg is not None:
   pts=np.einsum('nij,ni->nj',T[k],b);sel=region_ids(pts,A)==reg;k=k[sel];b=b[sel]
  take=min(left,len(k));ids.extend(k[:take]);bary.extend(b[:take]);left-=take
 if left:return None
 return np.array(ids,int),np.array(bary,float)
def material(P,F,x):
 if x is None:return None
 a,w=x;return np.einsum('nij,ni->nj',P[F[a]],w)

def source_truth_data(source,motion,retarget):
 S=source_assets(source,motion);A={k:np.asarray(v,float)for k,v in S['anchors'].items()};r=json.loads(retarget.read_text());assert r['anchors']==S['anchors']
 states=[actual_pose(S,{})]
 for row in r['poses']:
  rot={int(k):np.array(v,float)for k,v in row['target_local_rotations'].items()};states.append(actual_pose(S,rot))
 F=states[0][1];assert all(np.array_equal(F,x[1])for x in states)
 return [x[0]for x in states],F,A,r
def candidate_data(arm,fit,expo,read,rt):
 q=np.load(fit/f'{arm}-original.npz',allow_pickle=False);P,F,J,W,pr=[q[k]for k in ['P','F','J','W','protected']];r=json.loads((read/'native-readback.json').read_text());c=r['candidates'][arm]
 assert c['sha256']==sha(expo/f'{arm}.glb')
 ff=np.fromfile(read/f'{arm}-faces.u32',dtype='<u4').reshape(-1,3).astype(np.int32)
 assert sha(read/f'{arm}-faces.u32')==c['faces_sha256']
 # Native A components may reorder faces; verify exact directed face multiset.
 assert Counter(map(tuple,ff))==Counter(map(tuple,F))
 rows=[];err=[]
 for i,p in enumerate([None]+rt['poses']):
  f=read/f'{arm}-pose-{i}.f64';assert sha(f)==c['rows'][i]['positions_sha256'];a=np.fromfile(f,dtype='<f8').reshape(-1,3)
  assert a.shape==P.shape and np.isfinite(a).all()
  M=np.eye(4)[None].repeat(len(C['candidate_rig_names']),axis=0) if p is None else np.array(p['candidate_skin_transforms'])
  pred=skin_points(P.astype(float),J,W.astype(float)/W.astype(float).sum(1,keepdims=True),M)
  err.append(float(np.max(np.linalg.norm(a-pred,axis=1))));rows.append(a)
 owner=np.full(len(P),-1);ma=json.loads((expo/'map-private.json').read_text())[arm]
 for k,x in enumerate(ma['mappings']):owner[x['global_ids']]=k
 assert np.all(owner>=0)and np.all(owner[F]==owner[F[:,0],None])
 return {'P':rows,'F':F,'J':J,'W':W,'protected':pr,'external':q['external'],'owner':owner[F[:,0]],'native_max_vertex_error_mm':max(err),'native_error_each_pose_mm':err,'primitive_count':ma.get('primitive_count',len(ma['mappings']))}
def weld_for_gate(P,F,ownership):
 Ps=[];Fs=[];rowIds=[];offset=0
 for i in sorted(set(ownership)):
  ii=np.flatnonzero(ownership==i);f=F[ii];k=np.unique(f);v,m=np.unique(P[k]*.001,axis=0,return_inverse=True);mp=np.full(len(P),-1);mp[k]=m
  Ps.append(v);Fs.append(mp[f]+offset);offset+=len(v);rowIds.extend(ii.tolist())
 return np.concatenate(Ps),np.concatenate(Fs),np.array(rowIds,int)
def groups(P,F,A,weightparam):
 q=P[F].mean(1);ids=region_ids(q,A);labels=np.empty(len(q),object)
 names=weightparam['names'];r=weightparam['radius_mm']
 ds=np.stack([point_to_segment(q,np.asarray(a),np.asarray(b))/s for (a,b),s in zip(weightparam['segments'],r)],axis=1);k=ds.argmin(1)
 def label(n):
  if n in ('neck','head'):return 'neck'
  if n.startswith('left'):return 'leg.L'if n.endswith(('UpperLeg','LowerLeg','Foot'))else 'arm.L'
  if n.startswith('right'):return 'leg.R'if n.endswith(('UpperLeg','LowerLeg','Foot'))else 'arm.R'
  return 'trunk'
 for i,n in enumerate(names):labels[k==i]=label(n)
 for i,n in enumerate(C['region_names']):labels[ids==i]=n
 return labels
def contact(P,F,owner,labels,gate):
 u,t,ix=weld_for_gate(P,F,owner);pairs0=gate.exact(u,t,np.ones(len(t),bool));pairs=ix[pairs0];cat=Counter();attach=Counter();nonlocal_=Counter();inside=Counter();same=0
 adjacent={frozenset(('neck','trunk'))}
 for s in ['L','R']:
  adjacent|={frozenset((f'shoulder.{s}','trunk')),frozenset((f'shoulder.{s}',f'arm.{s}')),frozenset((f'hip.{s}','trunk')),frozenset((f'hip.{s}',f'leg.{s}'))}
 for i,j in pairs:
  a,b=labels[i],labels[j];k=' × '.join(sorted([str(a),str(b)]));cat[k]+=1;same+=int(owner[i]==owner[j])
  if a==b:inside[k]+=1
  elif frozenset((a,b))in adjacent:attach[k]+=1
  else:nonlocal_[k]+=1
 return {'rawStrictPairs':len(pairs),'samePrimitivePairs':same,'interPrimitivePairs':len(pairs)-same,'allSemanticCategories':dict(cat),'sameSemanticRegion':dict(inside),'anatomicallyAdjacentAttachmentCategories':dict(attach),'nonadjacentCategories':dict(nonlocal_)},pairs

def turn_values(P,F,reg,visible):
 # actual facet adjacency physical turns, two visible facets and same anatomical region.
 fn=norms(P,F);pairs=defaultdict(list)
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,-1)):pairs[tuple(sorted((a,b)))].append(i)
 result=[]
 for j in range(4):
  a=np.array([x for x in pairs.values()if len(x)==2 and visible[x[0]] and visible[x[1]] and reg[x[0]]==reg[x[1]]==j],dtype=int).reshape(-1,2)
  z=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',fn[a[:,0]],fn[a[:,1]]),-1,1))) if len(a) else np.array([])
  result.append({'edges':len(a),'p95_deg':float(np.quantile(z,.95))if len(a)else None})
 return result
def surface_rms(X,Y):
 d1=cKDTree(Y).query(X,workers=1)[0];d2=cKDTree(X).query(Y,workers=1)[0]
 return float(np.sqrt(.5*(np.mean(d1*d1)+np.mean(d2*d2))))
def overlap(a,b):
 z=a|b;return float((a&b).sum()/z.sum())if z.any()else None
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--export',type=Path,required=True);p.add_argument('--readback',type=Path,required=True);p.add_argument('--retarget',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists();fr=json.loads((a.export/'native-freeze.json').read_text());assert fr['prereg_code_sha256']==sha(ROOT/'code.sha256') and fr['retarget_private_sha256']==sha(a.retarget) and fr['rest_freeze_sha256']==sha(a.fit/'rest-freeze.json')
 for f,h in fr['files'].items():assert sha(a.export/f)==h
 rf=json.loads((a.fit/'rest-freeze.json').read_text());assert rf['training_manifest_sha256']==sha(a.train/'manifest.json')
 for f,h in rf['files'].items():assert sha(a.fit/f)==h
 # Only now open and evaluate the true source mesh at the sealed held transformations.
 a.out.mkdir();gate=loadGate(a.gate);start=time.monotonic();srcP,srcF,A,rt=source_truth_data(a.source,a.motion,a.retarget);R=Raster(a.raster);S=C['held_size'];wp=json.loads((a.fit/'common-weight-private.json').read_text())
 cand={k:candidate_data(k,a.fit,a.export,a.readback,rt)for k in 'AB'}
 sr={'P':srcP,'F':srcF,'owner':np.zeros(len(srcF),int)};arms={'source':sr,**cand}
 for k,x in arms.items():
  x['labels']=groups(x['P'][0],x['F'],A,wp);x['regions']=region_ids(x['P'][0][x['F']].mean(1),A)
  x['surfaceSamples']=sample(x['P'][0],x['F'],C['sample_count'],C['source_sample_seed']if k=='source'else C['candidate_sample_seed'])
  x['regionSamples']=[sample(x['P'][0],x['F'],C['region_source_count']if k=='source'else C['region_candidate_count'],(C['region_source_seeds']if k=='source'else C['region_candidate_seeds'])[i],reg=i,A=A)for i in range(4)]
 for k,x in cand.items():
  x['matches']=[]
  for i in range(4):
   a0=material(sr['P'][0],sr['F'],sr['regionSamples'][i]);b0=material(x['P'][0],x['F'],x['regionSamples'][i])
   if a0 is None or b0 is None:x['matches'].append(None);continue
   d,idx=cKDTree(b0).query(a0,workers=1);sel=d<=C['material_match_max_mm'];x['matches'].append((idx,sel,a0,b0))
 results={'source_sha256':C['source_sha256'],'motion_sha256':C['motion_sha256'],'native_freeze_sha256':sha(a.export/'native-freeze.json'),'rest_freeze_sha256':fr['rest_freeze_sha256'],'native_readback_sha256':sha(a.readback/'native-readback.json'),'scope':'Actual isolated source native body surface with original native skin weights, driven by transferred actual Pilot rotation keys; both original candidates use same weight field and transforms. Source known semantic isolation/rig/calibration; no original VRM motion, no production model or blind new identity. CPU rendered actual native geometry.','pose_roster':[None]+[{k:q[k]for k in ['action','key','time']}for q in rt['poses']],'arms':{k:{'rows':[]}for k in arms}}
 # Private held actual wire/clay board, candidate-only public-safe board.
 T=260;HH=T+38
 full=Image.new('RGB',(T*6,7*HH+64),(28,34,43));dr=ImageDraw.Draw(full)
 font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',16);big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',23)
 dr.text((8,7),'Actual connected torso/limb test | source vs A vs B | same native held pose',font=big,fill='white')
 dr.text((8,36),'Source, A separated, B connected. Left clay / right wire. Calibrated 30° yaw, 10° pitch.',font=font,fill='white')
 public=Image.new('RGB',(T*4,7*HH+64),(28,34,43));du=ImageDraw.Draw(public);du.text((8,7),'Actual original body prototypes | A separated / B connected',font=big,fill='white');du.text((8,36),'Matched 5970T; donor pixels omitted. Native keys from Run / Guard.',font=font,fill='white')
 private_pairs={}
 for i in range(7):
  roi_centers=np.stack([A[k]for k in C['region_anchor_names']]);M=np.eye(4)[None].repeat(len(C['candidate_rig_names']),axis=0)if i==0 else np.array(rt['poses'][i-1]['candidate_skin_transforms'])
  rr=[]
  for j,k in enumerate(C['region_anchor_names']):
   mx=M[C['candidate_rig_names'].index(k)];rr.append((mx@np.r_[roi_centers[j],1])[:3])
  roi_centers=np.array(rr)
  data={};vis={}
  for k,x in arms.items():
   P=x['P'][i];F=x['F'];data[k]=[R(P,F,v,S)for v in C['held_views']];visible=np.zeros(len(F),bool)
   for m,d,n,t in data[k]:visible[t[m]]=True
   vis[k]=visible
   c,pairs=contact(P,F,x['owner'],x['labels'],gate);private_pairs[f'{k}-{i}']=pairs
   row={'poseIndex':i,'strict':c,'normalTurns':turn_values(P,F,x['regions'],visible)}
   results['arms'][k]['rows'].append(row)
  src=material(sr['P'][i],sr['F'],sr['surfaceSamples'])
  for k,x in cand.items():
   P=x['P'][i];F=x['F'];row=results['arms'][k]['rows'][-1];actual=material(P,F,x['surfaceSamples']);row['sampledSymmetricRMSmm']=surface_rms(src,actual)
   per=[]
   for j,(sourceRow,candRow,v)in enumerate(zip(data['source'],data[k],C['held_views'])):
    a0=sourceRow[0];b0=candRow[0];rr={'view':v,'sourcePixels':int(a0.sum()),'candidatePixels':int(b0.sum()),'IoU':overlap(a0,b0),'regionIoU':[]}
    centers=project(roi_centers,v,S);yy,xx=np.mgrid[:S,:S]
    for h,rad in enumerate(C['region_radii_mm']):
     q=(xx+.5-centers[h,0])**2+(yy+.5-centers[h,1])**2<=(rad*S/C['ortho_width_mm'])**2;ss=int((a0&q).sum())
     rr['regionIoU'].append({'sourcePixels':ss,'IoU':overlap(a0&q,b0&q)if ss>=C['region_mask_min_source_pixels']else None})
    per.append(rr)
   row['views']=per;row['materialDisplacement']=[]
   for h,m in enumerate(x['matches']):
    if m is None:row['materialDisplacement'].append({'coverage':0.,'rms_mm':None});continue
    idx,sel,a0,b0=m;a1=material(sr['P'][i],sr['F'],sr['regionSamples'][h]);b1=material(P,F,x['regionSamples'][h]);e=(b1[idx]-b0[idx])-(a1-a0)
    row['materialDisplacement'].append({'coverage':float(sel.mean()),'valid':int(sel.sum()),'rms_mm':float(np.sqrt(np.mean(np.sum(e[sel]**2,axis=1))))if sel.any()else None})
  y=64+i*HH;tag='Bind/rest'if i==0 else f"{rt['poses'][i-1]['action']} key {rt['poses'][i-1]['key']} ({rt['poses'][i-1]['time']:.3f}s)"
  dr.text((8,y+1),tag,font=font,fill='white');du.text((8,y+1),tag,font=font,fill='white')
  for j,k in enumerate(['source','A','B']):
   x=arms[k];P=x['P'][i];F=x['F']
   for vmode in [0,1]:
    im=visual(R,P,F,C['held_views'][0],T,bool(vmode));full.paste(im,((j+vmode*3)*T,y+36))
    dr.text(((j+vmode*3)*T+6,y+19),k+(' wire'if vmode else ' clay'),font=font,fill='white')
    if k!='source':public.paste(im,((j-1+vmode*2)*T,y+36));du.text(((j-1+vmode*2)*T+6,y+19),k+(' wire'if vmode else ' clay'),font=font,fill='white')
  print('held actual state',i,[(k,results['arms'][k]['rows'][-1]['strict']['rawStrictPairs'],results['arms'][k]['rows'][-1].get('sampledSymmetricRMSmm'))for k in arms],flush=True)
 # Write private exact witness pair IDs for independent replay (not public).
 np.savez(a.out/'private-contact-pairs.npz',**private_pairs)
 full.save(a.out/'private-source-comparison.jpg',quality=91);public.save(a.out/'original-candidates-comparison.jpg',quality=92)
 # G1 actual exported bind physical topology and identical weight rule / protected exterior.
 for k,x in cand.items():
  results['arms'][k]['physical']=topology(x['P'][0],x['F']);results['arms'][k]['native_max_vertex_error_mm']=x['native_max_vertex_error_mm'];results['arms'][k]['native_error_each_pose_mm']=x['native_error_each_pose_mm'];results['arms'][k]['primitive_count']=x['primitive_count'];results['arms'][k]['weight_sum_max_error']=float(np.max(abs(x['W'].sum(1)-1)))
 aX=cand['A'];bX=cand['B'];maxp=0.;maxw=0.;idxsame=True
 for ring in aX['external']:
  # Identify by exact authored pre-export ring point, Pbind from actual exported native data is quantized.
  pa=np.load(a.fit/'A-original.npz')['P'];pb=np.load(a.fit/'B-original.npz')['P'];ia=np.flatnonzero(np.all(pa==ring,1));ib=np.flatnonzero(np.all(pb==ring,1));assert len(ia)==len(ib)==1
  maxp=max(maxp,float(np.linalg.norm(aX['P'][0][ia]-bX['P'][0][ib]))/1000);maxw=max(maxw,float(np.max(abs(aX['W'][ia]-bX['W'][ib]))));idxsame&=bool(np.array_equal(aX['J'][ia],bX['J'][ib]))
 cp=aX['F'][aX['protected']];cq=bX['F'][bX['protected']]
 protected=all(np.array_equal(aX[k][cp],bX[k][cq])for k in ('J','W')) and np.max(abs(aX['P'][0][cp]-bX['P'][0][cq]))<=1e-4
 # Actual boundary positions through all six native poses; evaluation held not used for fitting.
 ringmotion=[]
 pA=np.load(a.fit/'A-original.npz')['P'];pB=np.load(a.fit/'B-original.npz')['P']
 ia=[int(np.flatnonzero(np.all(pA==p,1))[0])for p in aX['external']];ib=[int(np.flatnonzero(np.all(pB==p,1))[0])for p in bX['external']]
 for p,q in zip(aX['P'],bX['P']):ringmotion.append(float(np.max(np.linalg.norm(p[ia]-q[ib],axis=1)))/1000)
 results['external_interface']={'bindMaxDeltaM':maxp,'weightMaxDelta':maxw,'jointIndexExact':idxsame,'protectedActualNativeBindFacesAndWeightsExact':bool(protected),'all7PoseRingMaxDeltaM':ringmotion,'scope':'External common cuffs/neck only. Connected B has no proximal seam boundary; A local attachment may intersect. Actual native GLB bytes, no source boundary copy.'}
 def allphys(k):
  q=results['arms'][k]['physical'];return q['triangles']==5970 and q['components']==(5 if k=='A'else 1)and q['euler']==(5 if k=='A'else -3)and q['boundaryCycles']==[24,24,24,24,32]and q['boundaryRegular']and q['nonManifold']==q['zeroArea']==q['wrongOrientation']==q['unused']==0
 A0=results['arms']['A']['rows'];B0=results['arms']['B']['rows'];AA=A0[1:];BB=B0[1:]
 mean=lambda x:float(np.mean(x))
 def metrics(x):
  return {'restRMSmm':x[0]['sampledSymmetricRMSmm'],'restIoUmean':mean([q['IoU']for q in x[0]['views']]),'restIoUmin':min(q['IoU']for q in x[0]['views']),'poseRMSmean':mean([q['sampledSymmetricRMSmm']for q in x[1:]]),'poseIoUmean':mean([z['IoU']for q in x[1:]for z in q['views']]),'materialCoverage':[x[0]['materialDisplacement'][i]['coverage']for i in range(4)],'materialRMSmeanRegion':[mean([p['materialDisplacement'][i]['rms_mm']for p in x[1:]])if all(p['materialDisplacement'][i]['rms_mm']is not None for p in x[1:])else None for i in range(4)],'regionIoUobservedCounts':[sum(z['regionIoU'][i]['IoU']is not None for p in x[1:]for z in p['views'])for i in range(4)],'regionIoUmean':[mean([z['regionIoU'][i]['IoU']for p in x[1:]for z in p['views']if z['regionIoU'][i]['IoU']is not None])if any(z['regionIoU'][i]['IoU']is not None for p in x[1:]for z in p['views'])else None for i in range(4)],'normalTurnRegionMeanP95':[mean([p['normalTurns'][i]['p95_deg']for p in x[1:]if p['normalTurns'][i]['p95_deg']is not None])if any(p['normalTurns'][i]['p95_deg']is not None for p in x[1:])else None for i in range(4)]}
 am,bm=metrics(A0),metrics(B0);results['arms']['A']['summary']=am;results['arms']['B']['summary']=bm
 gates={}
 gates['G1']=all(allphys(k)and results['arms'][k]['native_max_vertex_error_mm']<=.001 and results['arms'][k]['weight_sum_max_error']<=1e-6 for k in 'AB')and protected and maxp<=1e-7 and maxw==0 and idxsame and max(ringmotion)<=1e-7
 gates['G2']=bm['restRMSmm']<=7 and bm['restRMSmm']<=am['restRMSmm']+1 and bm['restIoUmean']>=.88 and bm['restIoUmin']>=.8 and bm['restIoUmean']>=am['restIoUmean']-.02
 gates['G3']=min(bm['materialCoverage'])>=.9 and all(b>=a-.05 for a,b in zip(am['materialCoverage'],bm['materialCoverage']))
 gates['G4']=bm['poseRMSmean']<=12 and bm['poseRMSmean']<=am['poseRMSmean']+1 and all(b['sampledSymmetricRMSmm']<=a['sampledSymmetricRMSmm']+3 for a,b in zip(AA,BB))and bm['poseIoUmean']>=.85 and bm['poseIoUmean']>=am['poseIoUmean']-.02 and all(b['IoU']>=a['IoU']-.05 for y,z in zip(AA,BB)for a,b in zip(y['views'],z['views']))
 aD,bD=am['materialRMSmeanRegion'],bm['materialRMSmeanRegion'];gates['G5']=None not in aD+bD and mean(bD)<=8 and mean(bD)<=.85*mean(aD) and all(b<=a+2 for a,b in zip(aD,bD))
 aR,bR=am['regionIoUmean'],bm['regionIoUmean'];gates['G6']=min(am['regionIoUobservedCounts']+bm['regionIoUobservedCounts'])>=12 and None not in aR+bR and min(bR)>=.75 and all(b>=a-.02 for a,b in zip(aR,bR))
 # No new anatomically nonadjacent contact category relative to true native source pose.
 src=results['arms']['source']['rows'];gates['G7']=B0[0]['strict']['rawStrictPairs']==0 and all(b['strict']['rawStrictPairs']<=a['strict']['rawStrictPairs']and not(set(b['strict']['nonadjacentCategories'])-set(s['strict']['nonadjacentCategories']))for a,b,s in zip(AA,BB,src[1:]))
 aN,bN=am['normalTurnRegionMeanP95'],bm['normalTurnRegionMeanP95'];gates['G8']=None not in aN+bN and all(q['edges']>=20 for k in [AA,BB]for x in k for q in x['normalTurns']) and all(b<=45 and b<=a+5 for a,b in zip(aN,bN))
 results['gates']={k:bool(x)for k,x in gates.items()};results['numericPass']=all(gates.values());results['elapsed_s']=time.monotonic()-start
 results['board_sha256']={k:sha(a.out/k)for k in ['private-source-comparison.jpg','original-candidates-comparison.jpg']}
 dump(a.out/'result.json',results);print('held result',sha(a.out/'result.json'),results['gates'],am,bm,flush=True)
if __name__=='__main__':main()
