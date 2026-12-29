"""Actual Akane 26 native hair label qualification and observed source-only masks/IDs."""
from pathlib import Path
import sys,json,hashlib,time,os,ast
import numpy as np
from scipy.ndimage import binary_erosion
from PIL import Image
D=Path(__file__).parent; E=Path(os.environ['ANIMAKE_E21_WORK'])
sys.path.insert(0,str(E))
from qualify import patch_assets,mesh_data,dense,union,vertex_groups,edge_groups,cKDTree,topology,subset,row_interval,Camera,raster,clay
S=[f'front-edge-{k}' for k in range(1,8)]+['hair-1']+[f'hair-{k}'for k in range(15,21)]
A=Path(os.environ['ANIMAKE_EAR_EVAL_SOURCE'])
s=ast.parse(A.read_text());exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name=='closest'],type_ignores=[]),'previous_source_distance','exec'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def camera(desc):return Camera(desc['target_m'],desc['picture_height_m'],desc['yaw_deg'],desc['pitch_deg'],tuple(reversed(desc['pixels'])))
def observed(P,T):
 c=(P.min(0)+P.max(0))/2;span=float(np.ptp(P,axis=0).max()*1.2);s=512;scale=s/span
 cams=[Camera(c,span,y,0,(s,s)) for y in (0,90,45)];M=[]
 for ca in cams:
  h,_,_=raster(ca(P),T,ca.size,one_sided=False);M.append(h>=0)
 ma,mb=M[:2];both=np.flatnonzero(ma.any(1)&mb.any(1));ra=[row_interval(a) for a in ma];rb=[row_interval(a) for a in mb];good=np.array([r for r in both if ra[r][2]==rb[r][2]==1]);lo,hi=int(both[0]),int(both[-1]);vf=len(good)/(hi-lo+1)
 nominal=np.linspace(lo,hi,11);stations=[];rows=[]
 for y in nominal:
  if not len(good):break
  yy=int(good[np.argmin(abs(good-y))])
  if abs(yy-y)>2:break
  a,b=ra[yy],rb[yy]
  stations.append([float(c[0]+((a[0]+a[1])*.5-s/2)/scale),float(c[1]-(yy+.5-s/2)/scale),float(c[2]-((b[0]+b[1])*.5-s/2)/scale),float((a[1]-a[0])*.5/scale),float((b[1]-b[0])*.5/scale)])
  rows.append({'row':yy,'nominalRow':float(y),'frontInterval':list(a[:2]),'sideInterval':list(b[:2])})
 stationok=len(stations)==11 and len(set(q['row']for q in rows))==11
 return dict(cameras=[x.describe()for x in cams],jointVerticalRows=hi-lo+1,singleIntervalFraction=vf,station11=stationok,rowGate=bool(hi-lo+1>=80 and vf>=.90 and stationok),stations=stations,rowPairs=rows),np.asarray(M)
def overlap_mask(masks,ids,selected):
 count=masks.sum(0);selected_mask=masks[selected].any(0)
 inside=np.zeros_like(ids,dtype=bool)
 for i in range(masks.shape[0]):
  inside|=binary_erosion(ids==i+1)&masks[i]
 return (count>=2)&selected_mask&inside
def main():
 st=time.monotonic()
 assert sha(D/'protocol.md')=='49cbea39b2e5187233ca21e39ae4621d54b386fc911c0f953e5ee236f725c654'
 assert sha(os.environ['ANIMAKE_AKANE_PATCH'])=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
 raw=patch_assets()[0]['PC_akane.fbx']; assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 G=mesh_data(raw);names=['Hair_ahoge','Hair_front','Hair_side','Hair_back'];Ps=[];Ts=[];NN=[];off=0
 for k,n in enumerate(names):
  p,t=G[n]['P'],G[n]['T'];Ps.append(p);Ts.append(t+off);NN.extend([k]*len(t));off+=len(p)
 P=np.vstack(Ps);T=np.vstack(Ts);W=dense(union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray')));L=vertex_groups(W[T],int(W.max()+1));assert len(T)==9647 and len(np.unique(L))==20
 front=np.asarray(NN)==1;fl,_=edge_groups(T[front]);labels=np.array(['hair-'+str(x+1)for x in L],dtype='U32');labels[front]=np.array(['front-edge-'+str(x+1)for x in fl])
 sets=[set(T[front][fl==i].ravel())for i in range(7)];assert len(set.intersection(*sets))==1 and all(len(sets[i]&sets[j])==1 for i in range(7)for j in range(i+1,7))
 hairlabels=sorted(np.unique(labels).tolist()); assert len(hairlabels)==26
 obs=[];rec={};mask_by={}
 for name in hairlabels:
  q,i=subset(P,T[labels==name]);g=topology(q,i);a,m=observed(q,i)
  gg=g['Euler']==2 and g['boundaryEdges']==0 and g['nonmanifoldEdges']==0 and g['sameDirected']==0 and g['degenerate']==0 and g['signedVolumeM3']>0 and g['strictSelf']==0
  yes=bool(gg and a['rowGate']); rec[name]={'sourceGeometry':g,'jointVerticalRows':a['jointVerticalRows'],'singleIntervalFraction':a['singleIntervalFraction'],'station11':a['station11'],'eligible':yes}
  if yes:
   assert name in S
   if name=='hair-1':a['stations'].reverse();a['rowPairs'].reverse()
   a['name']=name;a['nativeT']=len(i);a['rootEnd']='low'if name=='hair-1'else'high';a['labelID']=hairlabels.index(name)+1;obs.append(a);mask_by[name]=m
  print(name,len(i),yes,round(a['singleIntervalFraction'],4),flush=True)
 assert sorted(x['name']for x in obs)==sorted(S)
 obs=sorted(obs,key=lambda x:S.index(x['name']));masks=np.array([mask_by[x]for x in S]);assert masks.shape==(14,3,512,512)
 ctr=(P.min(0)+P.max(0))/2;span=float(np.ptp(P,axis=0).max()*1.2);cams=[Camera(ctr,span,y,0,(384,384))for y in (0,90,45)]
 hairP=P.copy();hairT=T.copy()
 Ps=[P];Ts=[T];ids=[np.asarray([hairlabels.index(x)+1 for x in labels],int)];off=len(P)
 nonhair=sorted(n for n in G if n not in names);alllabels=hairlabels+nonhair
 for n in nonhair:
  p,t=G[n]['P'],G[n]['T'];Ps.append(p);Ts.append(t+off);ids.append(np.full(len(t),alllabels.index(n)+1,int));off+=len(p)
 P0=np.vstack(Ps);T0=np.vstack(Ts);L0=np.concatenate(ids);selected=np.array([hairlabels.index(x)+1 for x in S]);fixed=~np.isin(L0,selected)
 H,HI=subset(P0,T0[fixed]);HL=L0[fixed].copy();anchor_mask=(HL<=26)|(HL==alllabels.index('Body')+1)
 af=HI[anchor_mask];at=HL[anchor_mask];anchors={}
 for a in obs:
  v=np.asarray(a['stations'][0][:3])[None];k,b,d=closest(v,H,af);pt=b[0]@H[af[k[0]]];dd=float(d[0]*1000);anchors[a['name']]={'observedRoot':v[0].tolist(),'parentLabel':alllabels[int(at[k[0]])-1],'qualified':dd<=4,'distanceMm':dd,'fixedPoint':pt.tolist() if dd<=4 else None}
 assert sum(a['qualified']for a in anchors.values())==12
 print('anchors',[(k,v['qualified'],round(v['distanceMm'],4),v['parentLabel'])for k,v in anchors.items()],flush=True)
 glob=[];visible=[];overlaps=[]
 for c in cams:
  V=[]
  for x in hairlabels:
   t=hairT[labels==x];h,_,_=raster(c(hairP),t,c.size,one_sided=False);V.append(h>=0)
  V=np.array(V);hit,_,_=raster(c(P0),T0,c.size,one_sided=False);v=np.zeros(c.size,np.int16);v[hit>=0]=L0[hit[hit>=0]]
  o=overlap_mask(V,v,selected-1);assert o.sum()>=100
  glob.append(V);visible.append(v);overlaps.append(o);print('train overlap',c.yaw,int(o.sum()),flush=True)
 glob=np.asarray(glob);visible=np.asarray(visible);overlaps=np.asarray(overlaps)
 O=D/'observations';F=D/'private-host';K=D/'private-truth'
 for x in (O,F,K):x.mkdir(mode=0o700)
 np.savez(O/'training-masks.npz',isolated=masks,globalIsolated=glob,visibleIDs=visible,overlap=overlaps)
 np.savez(F/'fixed-context.npz',P=H,I=HI,labels=HL,sourceTriangleIDs=np.flatnonzero(fixed))
 np.savez(K/'source-native.npz',P=P0,I=T0,labels=L0)
 R={'sourceActualSHA':hashlib.sha256(raw).hexdigest(),'sourceHairT':len(hairT),'sourceLabels':alllabels,'hairLabels':hairlabels,'selectedNames':S,'selectedIDs':selected.tolist(),'qualifiedSourceT':sum(a['nativeT']for a in obs),'retainedOriginalHairT':int(((HL>0)&(HL<=26)).sum()),'fixedNonHairT':int((HL>26).sum()),'sourceLabelQualification':rec,'lockObservations':obs,'globalCameras':[c.describe()for c in cams],'sourceAssistedRootAnchors':anchors,'sharedCrownGroup':S[:7],'sourceOverlapPixels':[int(m.sum())for m in overlaps],'observedMaskSHA':sha(O/'training-masks.npz'),'privateHostSHA':sha(F/'fixed-context.npz'),'privateSourceTruthSHA':sha(K/'source-native.npz'),'elapsedAcquisitionSeconds':time.monotonic()-st}
 assert R['qualifiedSourceT']==3880 and R['retainedOriginalHairT']==5767
 # Keep true target SHA/qualification only in preflight receipt; observation record has no actual target depth or selected vertices.
 savej(D/'acquisition-receipt.json',R)
 savej(O/'controls.json',{k:R[k] for k in ('sourceLabels','hairLabels','selectedNames','selectedIDs','lockObservations','globalCameras','sourceAssistedRootAnchors','sharedCrownGroup','sourceOverlapPixels','observedMaskSHA','privateHostSHA')})
 print('qualified',R['qualifiedSourceT'],R['retainedOriginalHairT'],R['elapsedAcquisitionSeconds'],flush=True)
if __name__=='__main__':main()
