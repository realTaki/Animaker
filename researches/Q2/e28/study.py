"""Q2/e28 native CC0 glint-only surface-following depth test.
No target glint Z in qualify/fit. Source-known actual iris/host deformation and oracle glint XY are shared input."""
import argparse,ast,collections,hashlib,json,sys,time,math,resource
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;S=D/'source-packet'
sys.path.insert(0,str(S))
# Canonical raster's GLB loader is absent on this minimal cloud source packet.
# Execute the exact original pinned, standalone Camera/_runs/raster definitions only;
# no rewrite of raster arithmetic, no GLB ingestion or dependency installation.
_rpath=S/'render_views.py'
_rpin=next(row.split()[0] for row in (S/'SOURCE-PACKET.sha256').read_text().splitlines() if row.split()[-1]=='render_views.py')
assert hashlib.sha256(_rpath.read_bytes()).hexdigest()==_rpin
_rtree=ast.parse(_rpath.read_text())
_rdefs=[n for n in _rtree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('Camera','_runs','raster')]
assert [n.name for n in _rdefs]==['Camera','_runs','raster']
exec(compile(ast.Module(body=_rdefs,type_ignores=[]),str(_rpath),'exec'),globals())
from strict_crossing_gate import exact
KEYS=('PUPIL_right','PUPIL_top','PUPIL_under','EYE_close')
GAZE=KEYS[:3]
SIDES=((13,17),(14,18))
VIEWS=((-60,0),(60,0),(-35,20),(35,-20),(0,25),(0,-25))
SOURCE_SEAL='9f4e6ea1ab9b826d8c8a0736fb9ce934262b47aae6124c0b44ce0d9e5a190a12'
def hf(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def data():
 assert hf(S/'SOURCE-PACKET.sha256')==SOURCE_SEAL
 # Verify byte seal only; held-array values are deliberately inaccessible until evaluate.
 for row in (S/'SOURCE-PACKET.sha256').read_text().splitlines():
  h,n=row.split(maxsplit=1);assert hf(S/n)==h
 raw=(S/'source-receipt.json').read_text();rc,end=json.JSONDecoder().raw_decode(raw);assert raw[end:]==chr(92)+'n';z=np.load(S/'native-neutral.npz');q={k:z[k]for k in z.files};P=q['P'];I=q['I'];owner=q['owner'];G=q['glintRows']
 assert P.shape==(2083,3) and I.shape==(3884,3) and len(G)==106
 assert rc['sourceFBXSHA']=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 assert all(ah(q[k])==rc['nativeNeutralExcerptSHA'][k]for k in q)
 q['receipt']=rc;q['known']={}
 obs=np.load(S/'source-known-pose-and-oracle-xy.npz')
 for k in KEYS:
  v=obs[k];assert ah(v)==rc['keys'][k]['sourceKnownArraySHA'] and np.array_equal(v[G,2],P[G,2]) and np.isfinite(v).all()
  q['known'][k]=v
 return q
def rays(P,I,faceids,pointsxy):
 """Frontmost actual projected triangle intersection, deterministic first tie. No unseen extrapolation."""
 t=P[I[faceids]];a,b,c=t[:,0],t[:,1],t[:,2];e=b-a;f=c-a
 x=pointsxy[:,0,None]-a[None,:,0];y=pointsxy[:,1,None]-a[None,:,1];den=e[:,0]*f[:,1]-e[:,1]*f[:,0]
 with np.errstate(divide='ignore',invalid='ignore'):
  u=(x*f[:,1]-y*f[:,0])/den;v=(e[:,0]*y-e[:,1]*x)/den
 ok=(abs(den)>1e-14)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
 depth=a[:,2]+u*e[:,2]+v*f[:,2];depth[~ok]=-np.inf
 j=depth.argmax(1);row=np.arange(len(j));zz=depth[row,j];w=np.c_[1-u[row,j]-v[row,j],u[row,j],v[row,j]]
 ids=faceids[j];valid=np.isfinite(zz)
 # For unsupported rows no downstream coefficient is used.
 assert np.isfinite(w[valid]).all() and np.max(abs(w[valid].sum(1)-1),initial=0)<1e-12
 return valid,ids,w,zz
def layout(q):
 P,I,O=q['P'],q['I'],q['owner'];res={}
 for iris,glint in SIDES:
  fi=np.flatnonzero(O==iris);gf=np.flatnonzero(O==glint);v=np.unique(I[gf])
  assert len(v)==53 and len(gf)==88 and len(fi)==120
  ok,tri,b,z=rays(P,I,fi,P[v,:2])
  assert ok.all()
  gap=P[v,2]-z
  assert gap.min()>0 and gap.max()<=.002
  # Recover exact bary surface support from actual original native neutral.
  zz=np.einsum('ni,ni->n',b,P[I[tri],2]);assert np.max(abs(zz-z))<1e-12
  res[str(glint)]={'rows':v,'irisFaces':fi,'glintFaces':gf,'neutralIrisFace':tri,'neutralIrisBary':b,'neutralGap':gap}
 assert np.array_equal(np.sort(np.concatenate([x['rows']for x in res.values()])),q['glintRows'])
 return res
def qualify():
 q=data();P,I=q['P'],q['I'];l=layout(q);rows={}
 for key,known in q['known'].items():
  rr=[]
  for k,a in l.items():
   v=a['rows'];ok,t,b,z=rays(known,I,a['irisFaces'],known[v,:2])
   old_t=a['neutralIrisFace'];old_b=a['neutralIrisBary'];oldp=np.einsum('ni,nij->nj',old_b,known[I[old_t]])
   old_normal=np.cross(known[I[old_t,1]]-known[I[old_t,0]],known[I[old_t,2]]-known[I[old_t,0]])
   good_anchor=np.linalg.norm(old_normal,axis=1)>1e-14
   rr.append({'glintOwner':int(k),'raysSupported':int(ok.sum()),'totalRows':len(v),'oldMaterialAnchorsNondegenerate':int(good_anchor.sum()),'eligible':bool(ok.all()and good_anchor.all()),'oracleXYShiftMaxMM':float(np.linalg.norm(known[v,:2]-P[v,:2],axis=1).max()*1000),'originalNeutralGapMM':[float(a['neutralGap'].min()*1000),float(np.median(a['neutralGap'])*1000),float(a['neutralGap'].max()*1000)]})
  rows[key]={'sides':rr,'eligible':all(x['eligible']for x in rr)}
 good=[k for k,r in rows.items()if r['eligible']];gate=sum(k in GAZE for k in good)>=2 and 'EYE_close'in good
 rec={'sourceSealSHA':SOURCE_SEAL,'sourceFBXSHA':q['receipt']['sourceFBXSHA'],'neutralRowsPerEye':53,'actualSourceKnownCases':rows,'eligible':good,'minimumTwoGazeAndOneBlink':gate,'readHeldZ':False,'interpretation':'Known actual native iris and oracle glint XY source support only. Recessed white not included; no full iris/lid method qualification.'}
 save(D/'qualification.json',rec)
 print(json.dumps(rec,indent=2),flush=True)
def fit():
 q=data();P,I=q['P'],q['I'];l=layout(q);qual=json.load((D/'qualification.json').open())
 assert qual['sourceSealSHA']==SOURCE_SEAL and qual['minimumTwoGazeAndOneBlink'] and not qual['readHeldZ']
 assert not (D/'candidate-freeze.json').exists()
 out={};transport={}
 for key in qual['eligible']:
  k=q['known'][key];A=k.copy();B=k.copy()
  for tag,a in l.items():
   v=a['rows'];gap=a['neutralGap'];ok,fi,b,z=rays(k,I,a['irisFaces'],k[v,:2]);assert ok.all()
   oldz=np.einsum('ni,ni->n',a['neutralIrisBary'],k[I[a['neutralIrisFace']],2])
   A[v,2]=oldz+gap;B[v,2]=z+gap
   arows=np.ones(len(P),bool);arows[q['glintRows']]=False
   assert np.array_equal(A[arows],k[arows]) and np.array_equal(B[arows],k[arows])
   assert np.array_equal(A[v,:2],k[v,:2]) and np.array_equal(B[v,:2],k[v,:2])
   transport[key+'_'+tag]={'neutralAnchorFaceSHA':ah(a['neutralIrisFace']),'neutralAnchorBarySHA':ah(a['neutralIrisBary']),'nativeGapSHA':ah(gap),'actualNewRayFaceSHA':ah(fi),'surfaceDepthDifferenceRMSmm':float(np.sqrt(np.mean((oldz-z)**2))*1000)}
  out[key+'_A']=A;out[key+'_B']=B
 np.savez_compressed(D/'candidates-private.npz',**out)
 fr={'sourceSealSHA':SOURCE_SEAL,'sourceNeutralSHA':q['receipt']['nativeNeutralExcerptSHA'],'qualificationSHA':hf(D/'qualification.json'),'caseOrder':qual['eligible'],'candidateArraySHA':{k:ah(v)for k,v in out.items()},'candidateFileSHA':hf(D/'candidates-private.npz'),'transport':transport,'targetDataReadBeforeFreeze':False,'sameOracleXY':True,'sameNativeOutsideGlint':True}
 save(D/'candidate-freeze.json',fr);print('Frozen actual A/B',hf(D/'candidate-freeze.json'),flush=True)
def intersect(P,q):
 I=q['I'];O=q['owner'];select=np.isin(O,(17,18))
 pairs=exact(P,I,select);native=q['originalT']
 return {tuple(sorted((int(native[i]),int(native[j]))))for i,j in pairs}
def degen(P,I):
 v=P[I];return np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)<1e-12
def edge(p,t):
 return np.linalg.norm(p[t[:,[1,2,0]]]-p[t],axis=2)
def face_normal(p,t):
 q=p[t];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
def masks(P,q,cam,g):
 I=q['I'];O=q['owner'];hit,bc,z=raster(cam(P),I,cam.size,one_sided=False)
 w=hit>=0;roi=np.zeros(hit.shape,bool);roi[w]=O[hit[w]]==g
 return hit,z,roi
def compare_view(ref,can):
 sm,cm=ref[2],can[2];sp=int(sm.sum());cp=int(cm.sum());b=sm&cm;u=sm|cm
 return {'referenceGlintPixels':sp,'candidateGlintPixels':cp,'visibleQualified':sp>=10,'IoU':float(b.sum()/u.sum())if sp>=10 else None,'commonDepthMAEmm':float(np.abs(ref[1][b]-can[1][b]).mean()*1000)if sp>=10 and b.any() else None,'falseExposurePixelsIfSourceAbsent':cp if sp==0 else None}
def actual_view_image(P,q,cam,glint):
 hit,dep,mask=masks(P,q,cam,glint);O=q['owner'];out=np.full((*hit.shape,3),247,np.uint8)
 palette={0:(201,194,191),8:(63,58,70),9:(63,58,70),13:(100,109,124),14:(100,109,124),17:(255,190,32),18:(255,190,32),34:(65,62,70),35:(65,62,70)}
 ok=hit>=0;out[ok]=(173,171,175)
 for k,c in palette.items():
  w=ok.copy();w[ok]=O[hit[ok]]==k;out[w]=c
 return Image.fromarray(out),int(mask.sum())
def evaluate():
 q=data();P,I,O=q['P'],q['I'],q['owner'];l=layout(q);G=q['glintRows'];fr=json.load((D/'candidate-freeze.json').open());qual=json.load((D/'qualification.json').open())
 assert not fr['targetDataReadBeforeFreeze'] and fr['sourceSealSHA']==SOURCE_SEAL and hf(D/'qualification.json')==fr['qualificationSHA'] and hf(D/'candidates-private.npz')==fr['candidateFileSHA']
 z=np.load(D/'candidates-private.npz');assert all(ah(z[k])==fr['candidateArraySHA'][k]for k in z.files)
 # Only after frozen candidate/qualification validation read true target Z.
 hidden=np.load(S/'held-native-glint-Z-private.npz')
 rows={};board={};glF=np.flatnonzero(np.isin(O,(17,18)));E=I[glF];vid2owner={int(v):int(o)for v,o in zip(q['originalT'],O)}
 for key in fr['caseOrder']:
  known=q['known'][key];T=known.copy();truth=hidden[key]
  assert ah(truth)==q['receipt']['keys'][key]['heldGlintZSHA']
  T[G,2]=truth
  truthcontacts=intersect(T,q);truedegen=degen(T,I);te=edge(T,E);tn=face_normal(T,E)
  row={'actualSourceGlintContacts':len(truthcontacts),'actualSourceDegenerateGlintFaces':int(truedegen[glF].sum()),'nativeSourceContactIDs':[list(p)for p in sorted(truthcontacts)]}
  for label,a in [('A',z[key+'_A']),('B',z[key+'_B'])]:
   outside=np.ones(len(P),bool);outside[G]=False
   assert np.array_equal(a[outside],T[outside]) and np.array_equal(a[G,:2],T[G,:2])
   err=np.abs(a[G,2]-T[G,2])*1000
   selfc=intersect(a,q);nov=selfc-truthcontacts;nd=degen(a,I)&~truedegen
   e=edge(a,E);valid=te>1e-9;estr=np.abs(e[valid]/te[valid]-1)
   n=face_normal(a,E);validn=(~truedegen[glF])&(~degen(a,I)[glF]);normals=np.degrees(np.arccos(np.clip(np.sum(n[validn]*tn[validn],axis=1),-1,1)))
   r={'nativeTrueRMSmm':float(np.sqrt(np.mean(err**2))),'nativeTrueP95mm':float(np.quantile(err,.95)),'nativeTrueMaxMM':float(err.max()),'newStrictNativeIDs':[list(p)for p in sorted(nov)],'newStrictCount':len(nov),'candidateContactCount':len(selfc),'newDegenerateCount':int(nd[glF].sum()),'edgeLengthRelativeP95':float(np.quantile(estr,.95))if len(estr)else None,'normalAngleP95deg':float(np.quantile(normals,.95))if len(normals)else None,'views':[],'sideGeometry':[],'newStrictKinds':dict(collections.Counter('/'.join(map(str,sorted((vid2owner[x],vid2owner[y]))))for x,y in nov)),
    'sameXYOutsideAndNativeTopology':True}
   for gs,c in l.items():
    v=c['rows'];g=int(gs);ok,_,_,depth=rays(T,I,c['irisFaces'],T[v,:2]);assert ok.all()
    targetgap=T[v,2]-depth;cgap=a[v,2]-depth
    r['sideGeometry'].append({'glintOwner':g,'heldNativeGapMinMedianMaxMM':[float(x*1000)for x in (targetgap.min(),np.median(targetgap),targetgap.max())],'candidateGapMinMedianMaxMM':[float(x*1000)for x in (cgap.min(),np.median(cgap),cgap.max())],'gapNegativeNativeRows':int((targetgap<0).sum()),'gapNegativeCandidateRows':int((cgap<0).sum()),'deformationDepthRMSmm':float(np.sqrt(np.mean((a[v,2]-T[v,2])**2))*1000)})
    center=P[v].mean(0)
    for yaw,pitch in VIEWS:
     cam=Camera(center,.10,yaw,pitch,(320,320))
     ref=masks(T,q,cam,g);can=masks(a,q,cam,g)
     m=compare_view(ref,can);m.update(glintOwner=g,yawDeg=yaw,pitchDeg=pitch);r['views'].append(m)
    if g==17:
     cam=Camera(center,.10,0,0,(320,320));board[(key,label)]=actual_view_image(a,q,cam,g)[0]
     board[(key,'source')]=actual_view_image(T,q,cam,g)[0]
   row[label]=r
  rows[key]=row
  print(key,'native source glint strict',row['actualSourceGlintContacts'],'A/B RMS',row['A']['nativeTrueRMSmm'],row['B']['nativeTrueRMSmm'],'A/B novel',row['A']['newStrictCount'],row['B']['newStrictCount'],flush=True)
 def summary(arm,keys):
  m=[rows[k][arm]for k in keys];vs=[v for s in m for v in s['views']if v['visibleQualified']]
  absent=[v for s in m for v in s['views']if v['falseExposurePixelsIfSourceAbsent']is not None]
  return {'meanNativeTrueRMSmm':float(np.mean([x['nativeTrueRMSmm']for x in m])),'maxNativeTrueRMSmm':max(x['nativeTrueRMSmm']for x in m),'maxP95mm':max(x['nativeTrueP95mm']for x in m),'qualifyingViewCount':len(vs),'meanVisibleOwnerIoU':float(np.mean([v['IoU']for v in vs]))if vs else None,'meanCommonDepthMAEmm':float(np.mean([v['commonDepthMAEmm']for v in vs]))if vs and all(v['commonDepthMAEmm']is not None for v in vs)else None,'emptyViewCount':len(absent),'maxFalseExposureEmptySourcePixels':max([v['falseExposurePixelsIfSourceAbsent']for v in absent],default=0),'totalNewStrictPairs':sum(x['newStrictCount']for x in m),'totalNewDegenerate':sum(x['newDegenerateCount']for x in m),'maxEdgeRelativeP95':max(x['edgeLengthRelativeP95']for x in m)if all(x['edgeLengthRelativeP95'] is not None for x in m)else None}
 allkeys=fr['caseOrder'];gkeys=[k for k in allkeys if k in GAZE];sm={a:summary(a,allkeys)for a in ('A','B')};sg={a:summary(a,gkeys)for a in ('A','B')};sb={a:summary(a,['EYE_close'])for a in ('A','B')}
 def gates(arm,m):
  return {'actualNativeRMSAndP95':m['maxNativeTrueRMSmm']<=.5 and m['maxP95mm']<=1.,'nativeGlintShape':m['maxEdgeRelativeP95'] is not None and m['maxEdgeRelativeP95']<=.20 and m['totalNewDegenerate']==0,
    'actualSourceRelativePhysical':m['totalNewStrictPairs']==0,'actualHeldVisibleOwner':m['qualifyingViewCount']>=2 and m['meanVisibleOwnerIoU'] is not None and m['meanVisibleOwnerIoU']>=.95 and m['meanCommonDepthMAEmm']is not None and m['meanCommonDepthMAEmm']<=.50,
    'sourceEmptyNoFalseExposure':m['maxFalseExposureEmptySourcePixels']<=2,'exactSourceXYAndOutside':all(rows[k][arm]['sameXYOutsideAndNativeTopology']for k in allkeys)}
 ga={a:gates(a,sm[a])for a in ('A','B')}
 x,y=sm['A'],sm['B'];relative={'bothAbsolute':all(ga['A'].values())and all(ga['B'].values()),'nativeDepthBenefitOrStrongBaselineNoninferiority':y['meanNativeTrueRMSmm']<=.8*x['meanNativeTrueRMSmm'] if x['meanNativeTrueRMSmm']>.1 else y['meanNativeTrueRMSmm']<=x['meanNativeTrueRMSmm']+.02,
 'visibleNoninferiority':x['meanVisibleOwnerIoU']is not None and y['meanVisibleOwnerIoU']is not None and y['meanVisibleOwnerIoU']>=x['meanVisibleOwnerIoU']-.02 and x['meanCommonDepthMAEmm']is not None and y['meanCommonDepthMAEmm']is not None and y['meanCommonDepthMAEmm']<=x['meanCommonDepthMAEmm']+.1,
 'physicalNoninferiority':all(set(tuple(p)for p in rows[k]['B']['newStrictNativeIDs'])<=set(tuple(p)for p in rows[k]['A']['newStrictNativeIDs']) for k in allkeys)}
 # One board, actual geometric owner diagnostic rather than source texture/render art.
 choices=[*gkeys[:2],'EYE_close'];im=Image.new('RGB',(960,3*338+26),(255,255,255));dr=ImageDraw.Draw(im)
 for j,s in enumerate(('source','A','B')):dr.text((j*320+6,4),{'source':'Actual author source','A':'A material anchor','B':'B ray-depth follow'}[s],fill=(20,20,20))
 for j,key in enumerate(choices):
  for i,s in enumerate(('source','A','B')):
   im.paste(board[(key,s)],(i*320,26+j*338));dr.text((i*320+6,30+j*338),key,fill=(20,20,20))
 im.save(D/'actual-owner-board.jpg',quality=92)
 out={'sourceScope':'Actual known native iris/head/lids and full projected glint XY oracle; withheld actual author glint Z only. Native white recessed source not a compatible test of whole iris-lid method. This is local glint depth transport, no generic gaze reconstruction/art/renderer parity.','sourceSealSHA':SOURCE_SEAL,'candidateFreezeSHA':hf(D/'candidate-freeze.json'),'qualificationSHA':hf(D/'qualification.json'),'cases':rows,'allSummary':sm,'gazeSummary':sg,'blinkSummary':sb,'absolute':ga,'relative':relative,'strictAdoption':all(relative.values()),'boardSHA':hf(D/'actual-owner-board.jpg')}
 save(D/'result.json',out);print(json.dumps({'all':sm,'gaze':sg,'blink':sb,'absolute':ga,'relative':relative,'strict':out['strictAdoption']},indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['qualify','fit','evaluate']);a=p.parse_args();t=time.monotonic()
 if a.stage=='qualify':assert not (D/'qualification.json').exists();qualify()
 elif a.stage=='fit':fit()
 else:assert not (D/'result.json').exists();evaluate()
 print('stage seconds',time.monotonic()-t,'peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
