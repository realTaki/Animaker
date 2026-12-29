"""Held actual original author fields after all A/B candidate sidecars freeze; actual full native visibility and physics."""
from tip_dorsal import *
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import subprocess
def stat(v):
 a=np.linalg.norm(v,axis=1)*1000
 return {'V':int(len(a)),'RMSMM':float(np.sqrt(np.mean(a*a)))if len(a)else None,'p95MM':float(np.percentile(a,95))if len(a)else None,'maxMM':float(a.max())if len(a)else None}
def normals(p,F):
 t=p[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);z=np.linalg.norm(v,axis=1);return np.divide(v,z[:,None],out=np.zeros_like(v),where=z[:,None]>1e-14),z
def phys(p,F,sel,base_n,base_z):
 n,z=normals(p,F)
 return {'strict':set(map(tuple,exact(p,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((z<=1e-14)&sel))),'flip':set(map(int,np.flatnonzero(sel&(z>1e-14)&(base_z>1e-14)&(np.einsum('ij,ij->i',n,base_n)<0))))}
def rel(a,b):return {k:{'reference':len(v),'candidate':len(b[k]),'new':len(b[k]-v),'removed':len(v-b[k]),'newNativeIDs':sorted(b[k]-v)}for k,v in a.items()}
def edgebound(P,F,L):
 E=collections.defaultdict(list)
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,1)):E[tuple(sorted((int(a),int(b))))].append(i)
 ans=[]
 for (a,b),ii in E.items():
  if len(ii)!=2 or not(L[a]or L[b]):continue
  m=P[[a,b]].mean(0)
  if min(abs(m[0]-.632),abs(m[1]-1.1169))<=.002:ans.append(ii)
 return np.asarray(ans,dtype=int).reshape(-1,2)
def angle(p,F,e):
 n,z=normals(p,F);a,b=e.T;ok=(z[a]>1e-14)&(z[b]>1e-14);h=np.full(len(e),np.nan);h[ok]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[a[ok]],n[b[ok]]),-1,1)));return h
def boundary(p,F,e,base):
 a=angle(p,F,e);ok=np.isfinite(a)&np.isfinite(base);q=abs(a[ok]-base[ok]);return {'validNativeEdges':int(ok.sum()),'newUndefinedEdges':int((np.isfinite(base)&~np.isfinite(a)).sum()),'p95ChangeDeg':float(np.percentile(q,95))if len(q)else None,'maxChangeDeg':float(q.max())if len(q)else None}
def seamgroups(P):
 u,ids,ct=np.unique(P,axis=0,return_inverse=True,return_counts=True)
 return [np.flatnonzero(ids==i)for i in np.flatnonzero(ct>1)]
def seamgap(p,gs):return float(max((np.linalg.norm(p[x,None]-p[None,x],axis=2).max()*1000 for x in gs),default=0.))
def renders(p,F,k):
 C=cam(k);h,_,depth=raster(C(p),F,C.size,one_sided=False);im=clay(p,F,h,C);return h,depth,im
def localmask(h,sel):return (h>=0)&sel[np.maximum(h,0)]
def nocrop(v):
 y,x=np.where(v);return bool(len(x) and x.min()>2 and x.max()<N-3 and y.min()>2 and y.max()<N-3)
def held(a,b,sel):
 v=localmask(a[0],sel);w=localmask(b[0],sel);i=v&w;u=v|w
 return {'sourceVisiblePx':int(v.sum()),'candidateVisiblePx':int(w.sum()),'commonPx':int(i.sum()),'bothMasksUnclipped':nocrop(v)and nocrop(w),'IoU':float(i.sum()/u.sum())if u.any()else None,'depthMAEMM':float(np.mean(abs(a[1][i]-b[1][i]))*1000)if i.any()else None}
def ag(rows):
 v=list(rows.values());i=[x['IoU']for x in v];d=[x['depthMAEMM']for x in v]
 return {'allFiveQualified':len(v)==5 and all(x['commonPx']>=500 and x['bothMasksUnclipped']for x in v),'meanIoU':float(np.mean(i))if None not in i else None,'minIoU':float(min(i))if None not in i else None,'meanDepthMAEMM':float(np.mean(d))if None not in d else None}
def trepro(g,p,target):
 try:
  d=[]
  for name,k in TRAIN:d.extend(measure(draw_obs(g,p,k)[0],name)[0])
  err=(np.asarray(d)-target)*1000
  return {'valid':True,'MAEMM':float(abs(err).mean()),'maxMM':float(abs(err).max()),'errorsMM':err.tolist()}
 except ValueError as e:return {'valid':False,'MAEMM':None,'maxMM':None,'error':str(e)}
def board(ims,key,out):
 n=260;kinds=(('train','top'),('train','profile'),('held',str(HELD[0])),('held',str(HELD[1])))
 b=Image.new('RGB',(4*(n+6)+12,64+len(kinds)*(n+29)),'#eef2f7');d=ImageDraw.Draw(b);ft=lambda z:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',z)
 d.text((7,6),f'Actual Akane {key} | matched dorsal terminal shape families',font=ft(21),fill='#263546')
 for j,k in enumerate(('T','N','A','B')):d.text((7+j*(n+6),36),{'T':'Actual author target','N':'Native neutral','A':'3-control profile','B':'4-control + curvature'}[k],font=ft(15),fill='#263546')
 for i,(a,k) in enumerate(kinds):
  y=62+i*(n+29);d.text((8,y),f'{a}: {k}',font=ft(14),fill='#263546')
  for j,z in enumerate(('T','N','A','B')):b.paste(Image.fromarray(ims[a,k,z]).resize((n,n),Image.Resampling.LANCZOS),(6+j*(n+6),y+22))
 b.save(out,quality=92)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=S,check=True)
 t0=time.monotonic();q=json.loads((S/'tip-neutral-qualification.json').read_text());o=json.loads((S/'observations/acquisition.json').read_text());fr=json.loads((S/'frozen/freeze.json').read_text())
 assert fr['protocolSHA']==hf(S/'protocol.md')and fr['sourceAcquisitionSHA']==hf(S/'observations/acquisition.json')and fr['actualNeutralFieldNeverRequestedTargetValues']and fr['sourceTargetTruthNeverOpenedByFit'] and fr['eligibleTargets']==o['actualEligibleKeys']
 g=load(raw(),True);assert attrs(g)==o['actualOriginalNativeAttrs']==fr['actualSourceNativeAttrs']
 h=json.loads((S/'truth-private/author-hashes.json').read_text());assert h['actualSourceAcquisitionSHA']==fr['sourceAcquisitionSHA'] and all(ah(g['truth'][k])==h['privateOriginalAuthorFieldHashes'][k]for k in KEYS)
 P,F=g['P'],g['T'];L,C,O=domains(g);sel=L[F].any(1);dorsal=L&(P[:,1]>1.1169);_,rs=from_neutral(q);M=dorsal_design(g,rs);assert ah(M)==fr['actualDorsalDesignSHA']
 E=edgebound(P,F,dorsal);an=angle(P,F,E);gs=seamgroups(P);bn,bz=normals(P,F);neutralphys=phys(P,F,sel,bn,bz)
 out=S/'evaluated';out.mkdir(exist_ok=False);results={}
 for key in o['actualEligibleKeys']:
  st=time.monotonic();dd=out/key;dd.mkdir();md=dd/'actual-local-masks';md.mkdir()
  td=g['truth'][key];T=P+td;vv={}
  for a in ('A','B'):
   path=S/'frozen'/f'{key}-{a}-positions.npy';r=fr['arms'][key][a];v=np.load(path);assert hf(path)==r['positionFileSHA']and ah(v)==r['positionSHA']and np.array_equal(v[~dorsal],P[~dorsal])
   vv[a]=v
  active=np.linalg.norm(td,axis=1)>.000025
  for p in vv.values():active|=np.linalg.norm(p-P,axis=1)>.000025
  assert (L&active).any()and (C&active).any()
  dose={}
  for t in (.5,1.):
   A={'T':P+t*td,'N':P}|{k:P+t*(v-P)for k,v in vv.items()};true=A['T'];sphys=phys(true,F,sel,bn,bz);d={}
   for a,p in A.items():
    r=stat((p-true)[C&active]);v=stat((p-true)[L&active]);z=neutralphys if a=='N'else sphys if a=='T'else phys(p,F,sel,bn,bz)
    d[a]={'coreActiveXYZ':r,'localActiveXYZ':v,'boundary':boundary(p,F,E,an),'maxCoincidentGapMM':seamgap(p,gs),'sourceRelativePhysical':rel(sphys,z),'neutralRelativePhysical':rel(neutralphys,z)}
   dose[str(t)]=d
  A={'T':T,'N':P}|vv;ims={};hs={a:{}for a in ('N','A','B')};target=np.asarray(o['actualTargets'][key]['actualObservedValuesM'])
  tr={a:trepro(g,p,target)for a,p in A.items()if a!='T'}
  for name,k in TRAIN:
   for a,p in A.items():
    m,h,z=draw_obs(g,p,k);ims['train',name,a]=clay(p,F[O],h,cam(k))
    Image.fromarray(m.astype('u1')*255).save(md/f'train-{name}-{a}.png')
  for k in HELD:
   w={a:renders(p,F,k)for a,p in A.items()}
   for a,rs0 in w.items():
    m=localmask(rs0[0],sel);Image.fromarray(m.astype('u1')*255).save(md/f'held-{k[0]}-{k[1]}-{a}.png')
    if k in HELD[:2]:ims['held',str(k),a]=rs0[2]
    if a!='T':hs[a][str(k)]=held(w['T'],rs0,sel)
  hh={a:ag(v)for a,v in hs.items()};d1=dose['1.0'];base=d1['N']
  def rr(a,k):return d1[a][k]['RMSMM']
  def pn(a,t):return sum(v['new']for v in dose[str(t)][a]['sourceRelativePhysical'].values())
  def gates(a):
   f=fr['arms'][key][a];e=tr[a];h=hh[a];c=hh['N']
   return {'solverAndNativeExact':bool(f['solverSuccess']and f['withinBounds']and f['actualMaxNativeDisplacementMM']<=20),'train':bool(e['valid']and e['MAEMM']<=.35 and e['maxMM']<=1.5),'core':bool(rr(a,'coreActiveXYZ')<=1 and rr(a,'coreActiveXYZ')<=.7*rr('N','coreActiveXYZ')),'local':bool(rr(a,'localActiveXYZ')<=1 and rr(a,'localActiveXYZ')<=.8*rr('N','localActiveXYZ')),'heldMask':bool(h['allFiveQualified']and h['meanIoU']>=.90 and h['minIoU']>=.80 and h['meanIoU']>=c['meanIoU']),'heldDepth':bool(h['meanDepthMAEMM']is not None and c['meanDepthMAEMM']is not None and h['meanDepthMAEMM']<=.5 and h['meanDepthMAEMM']<=c['meanDepthMAEMM']),'sourceRelativePhysical':all(pn(a,t)==0 and dose[str(t)][a]['maxCoincidentGapMM']<=.01 for t in (.5,1.)),'boundary':all(dose[str(t)][a]['boundary']['p95ChangeDeg']is not None and dose[str(t)][a]['boundary']['p95ChangeDeg']<=5 and dose[str(t)][a]['boundary']['newUndefinedEdges']==0 for t in (.5,1.))}
  absolute={a:gates(a)for a in ('A','B')}
  cp={'core10pct':rr('B','coreActiveXYZ')<=.9*rr('A','coreActiveXYZ'),'localNoWorse':rr('B','localActiveXYZ')<=rr('A','localActiveXYZ'),'trainNoninferior':tr['A']['MAEMM']is not None and tr['B']['MAEMM']is not None and tr['B']['MAEMM']<=tr['A']['MAEMM']+.05,'heldIoUNoninferior':hh['A']['meanIoU']is not None and hh['B']['meanIoU']is not None and hh['B']['meanIoU']>=hh['A']['meanIoU']-.01,'heldDepthNoninferior':hh['A']['meanDepthMAEMM']is not None and hh['B']['meanDepthMAEMM']is not None and hh['B']['meanDepthMAEMM']<=hh['A']['meanDepthMAEMM']+.05,'physicalIDSubset':all(all(set(map(str,dose[str(t)]['B']['sourceRelativePhysical'][z]['newNativeIDs']))<=set(map(str,dose[str(t)]['A']['sourceRelativePhysical'][z]['newNativeIDs']))for z in ('strict','degenerate','flip'))for t in (.5,1.)),'boundaryNoninferior':all(dose[str(t)]['A']['boundary']['p95ChangeDeg']is not None and dose[str(t)]['B']['boundary']['p95ChangeDeg']is not None and dose[str(t)]['B']['boundary']['p95ChangeDeg']<=dose[str(t)]['A']['boundary']['p95ChangeDeg']+1 for t in (.5,1.))}
  cp={k:bool(v)for k,v in cp.items()}
  board(ims,key,dd/'actual-tip-board.jpg')
  act=np.linalg.norm(td,axis=1)>.000025
  res={'originalSourceAuthorFieldSHA':ah(td),'sourceOriginalAuthorAllActiveRows':int(act.sum()),'sourceOutsideLocalActiveRows':int((act&~L).sum()),'sourceOutsideDorsalActiveRows':int((act&~dorsal).sum()),'sourceUnmodeledLocalVentralActualXYZ':stat(td[L&~dorsal&act]),'sourceOutsideLocalActualXYZ':stat(td[~L&act]),'activeLocalUnion':int((active&L).sum()),'activeCoreUnion':int((active&C).sum()),'doseGeometryAndPhysical':dose,'actualTrain':tr,'actualHeld':hs,'actualHeldAggregate':hh,'absoluteGates':absolute,'comparativeGates':cp,'absolutePassed':{a:sum(z.values())for a,z in absolute.items()},'comparativePassed':sum(cp.values()),'recommendBScoped':bool(all(absolute['B'].values())and all(cp.values())),'actualBoardSHA':hf(dd/'actual-tip-board.jpg'),'actualLocalMaskSHA':{p.name:hf(p)for p in md.iterdir()},'elapsedS':time.monotonic()-st}
  results[key]=res
  print(key,'core/local RMS',[(a,rr(a,'coreActiveXYZ'),rr(a,'localActiveXYZ'))for a in ('N','A','B')],'train MAE',[(a,tr[a]['MAEMM'])for a in ('N','A','B')],'held',hh,'absolute',absolute,'comparative',cp,flush=True)
  print('native source relative new',[(t,a,{z:v['new']for z,v in dose[t][a]['sourceRelativePhysical'].items()},dose[t][a]['boundary']['p95ChangeDeg'])for t in ('0.5','1.0')for a in ('T','N','A','B')],flush=True)
 report={'actualSourceFBXSHA':sha(raw()),'actualProtocolSHA':hf(S/'protocol.md'),'actualCandidateFreezeSHA':hf(S/'frozen/freeze.json'),'actualSourceAcquisitionSHA':hf(S/'observations/acquisition.json'),'qualifiedTargets':o['actualEligibleKeys'],'abstainedTargets':[k for k in KEYS if k not in o['actualEligibleKeys']],'actualResults':results,'sharedBRecommendation':bool(len(results)>0 and all(v['recommendBScoped']for v in results.values())),'elapsedS':time.monotonic()-t0,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'Two genuine correlated actual native author fingertip geometry endpoints with source-informed shared dorsal support; original UV/rig/source preserved; no source-independent or runtime/whole hand claim.'}
 wr(out/'result.json',report);print('FINAL',[(k,v['absolutePassed'],v['comparativePassed'])for k,v in results.items()],report['sharedBRecommendation'],report['elapsedS'],report['processMaxRSSKiB'],flush=True)
if __name__=='__main__':main()
