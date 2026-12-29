"""Actual source layered jacket matched diagnosis; candidate selected source fields freeze before target author data."""
from model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact
import time,subprocess
def move(host,links,key,mask):
 z=host['P']+host['shapes'][key];f=links['f'][mask];tri=z[f];b=links['bary'][mask];o=links['offset'][mask]
 area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);assert np.all(area>1e-14)
 return np.einsum('ni,nij->nj',b,tri)+np.einsum('nij,nj->ni',frame(tri),o)
def stat(d):
 z=np.linalg.norm(d,axis=1)*1000
 return {'n':len(z),'rmsMM':float(np.sqrt(np.mean(z*z)))if len(z)else None,'p95MM':float(np.percentile(z,95))if len(z)else None,'maxMM':float(z.max())if len(z)else None}
def contacts(g,poses,T):
 p=[];f=[];names=[];vid=0;fid=0;local=[];sel=[]
 for i,n in enumerate(NAMES):
  z=poses[n];v=g[n];p.append(z);f.append(v['T']+vid);names.extend([i]*len(v['T']));local.extend(range(len(v['T'])));s=np.zeros(len(v['T']),bool)
  if n=='C_jacket':s[T]=True
  sel.extend(s.tolist());vid+=len(z);fid+=len(s)
 q=np.vstack(p);F=np.vstack(f);own=np.array(names);local=np.array(local);s=np.asarray(sel);pairs=exact(q,F,s);out={'outerSelf':set(),'outerBody':set(),'outerInner':set()}
 for i,j in pairs:
  a,b=own[i],own[j];assert 2 in (a,b)
  if a==b:out['outerSelf'].add((int(local[i]),int(local[j])))
  else:out[('outerBody','outerInner')[min(a,b)]].add((int(local[j]if b==2 else local[i]),int(local[i]if a<2 else local[j])))
 t=poses['C_jacket'][g['C_jacket']['T'][T]];ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);out['degenerate']=set(map(int,T[ar<=1e-14]))
 return out,ar
def trans_support(g,V,T,W):
 weight=dict(zip(map(int,V),W));cc=main_comp(g)[2];ed=set();adj=collections.defaultdict(list)
 for i in cc['rawFaceIndices']:
  q=g['F'][i]
  for a,b in zip(q,np.roll(q,1)):
   if abs(weight[int(a)]-weight[int(b)])>=.10:ed.add(tuple(sorted((int(a),int(b)))))
 for t in T:
  for a,b in zip(g['T'][t],np.roll(g['T'][t],1)):adj[tuple(sorted((int(a),int(b))))].append(int(t))
 dyads=np.array([adj[e]for e in sorted(ed)if len(adj[e])==2],int).reshape(-1,2);assert len(ed)>0 and len(dyads)>0
 return np.asarray(sorted(ed)),dyads
def transition(P,Q,g,edges,dyads):
 def e(x):return np.linalg.norm(x[edges[:,1]]-x[edges[:,0]],axis=1)
 a,b=e(P),e(Q);valid=(a>1e-9)&(b>1e-9);z=np.abs(np.log(b[valid]/a[valid]));assert len(z)>0
 def angle(p):
  x=p[g['T']];n=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]);v=np.linalg.norm(n,axis=1);n=n/np.maximum(v[:,None],1e-20);d=np.degrees(np.arccos(np.clip((n[dyads[:,0]]*n[dyads[:,1]]).sum(1),-1,1)));v=(v[dyads]>1e-14).all(1);return d,v
 x,i=angle(P);y,j=angle(Q);k=i&j;v=abs(x[k]-y[k]);assert len(v)>0
 return {'edgeCount':len(edges),'validEdgeCount':int(valid.sum()),'edgeLogRatioP95':float(np.percentile(z,95)),'edgeLogRatioMax':float(z.max()),'internalDihedralCount':len(dyads),'validDihedralCount':int(k.sum()),'actualSourceDihedralErrorP95Deg':float(np.percentile(v,95)),'actualSourceDihedralErrorMaxDeg':float(v.max())}
def board(out,ims,rows,kind):
 n=240;arms=('N','T','A','B')if kind=='actual'else ('T','A','B');cols=len(arms)*2;rh=240;im=Image.new('RGB',(cols*(n+7)+16,74+len(rows)*(rh+41)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((8,8),'Actual Akane native three-layer jacket stack / '+kind,font=font(20),fill='#263849')
 for j,y in enumerate((0,35)):
  for k,a in enumerate(arms):d.text((8+(j*len(arms)+k)*(n+7),43),f'{y:+d}° '+{'N':'neutral','T':'true source','A':'body host','B':'layer host'}[a],font=font(14),fill='#263849')
 for i,(key,r)in enumerate(rows.items()):
  y=74+i*(rh+41);d.text((8,y),f"{key} | active RMS A/B {r['A']['activeUnion']['rmsMM']:.3f}/{r['B']['activeUnion']['rmsMM']:.3f}mm",font=font(15),fill='#263849')
  for j,v in enumerate((0,35)):
   for k,a in enumerate(arms):
    q=ims[key,v,a]
    if kind=='local mask':q=np.asarray(q[1],np.uint8)*255;q=np.repeat(q[:,:,None],3,axis=2)
    else:q=q[0]
    im.paste(Image.fromarray(q).resize((n,n),Image.Resampling.LANCZOS),(8+(j*len(arms)+k)*(n+7),y+22))
 fn=out/f'actual-{kind.replace(" ","-")}-board.jpg';im.save(fn,quality=92);return hf(fn)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],check=True,cwd=D);start=time.monotonic();A,tex=raw();g=load(A,target=False);q=json.loads((D/'source-qualification.json').read_text());assert attrs(g)==q['actualOriginalSourceNativeAttributes'];V,T,L,W=neutral_links(g);assert ah(V)==q['actualOriginalMainTargetVSHA']and ah(T)==q['actualOriginalMainTargetTSHA']and ah(W)==q['actualSourceNeutralHostWeightSHA']
 E,Y=trans_support(g['C_jacket'],V,T,W);center,span=camera(g,V);assert center.tolist()==q['actualNativeCameraCenter']and span==q['actualNativeCameraSpan'];t=time.monotonic();fd=D/'frozen';fd.mkdir(exist_ok=False);fr={'actualSourceNativeAttrs':attrs(g),'actualSourceFBX':sha(A),'protocolSHA':hf(D/'protocol.md'),'qualificationSHA':hf(D/'source-qualification.json'),'actualFixedCameraCenter':center.tolist(),'actualFixedCameraSpan':span,'actualTransitionEdges':E.tolist(),'actualTransitionDihedralPairIds':Y.tolist(),'sourceTargetOuterDPNeverRequestedBeforeFreeze':True,'cases':{}}
 p=g['C_jacket']['P'][V];aa=np.ones(len(V),bool);bb=W>0
 for key in KEYS:
  assert all(ah(g[n]['shapes'][key])==q['actualKnownNativeSourceHostFieldDifferences'][key]['knownOriginalSourceHostDPSHA'][n]for n in NAMES[:2])
  a=move(g['SiroinoSotai_PC'],L['body'],key,aa);b=a.copy();inner=move(g['C_inner'],L['inner'],key,bb);b[bb]=(1-W[bb,None])*a[bb]+W[bb,None]*inner;assert np.array_equal(a[~bb],b[~bb])and np.isfinite(a).all()and np.isfinite(b).all()
  rec={}
  for arm,z in [('A',a-p),('B',b-p)]:
   fn=fd/f'{key}-{arm}-delta.npy';np.save(fn,z);assert np.array_equal(np.load(fn),z);rec[arm]={'actualNativeDPArraySHA':ah(z),'actualNativeDPFileSHA':hf(fn),'actualNativeMaxDPmm':float(np.linalg.norm(z,axis=1).max()*1000)}
  fr['cases'][key]=rec
 fr['actualCandidateSidecarSeconds']=time.monotonic()-t;wr(fd/'freeze.json',fr);print('freeze',hf(fd/'freeze.json'),flush=True)
 # Actual true independent target native source field accessed after both sidecars frozen.
 truth=load(A,target=True);d0=mesh_data(A);assert attrs(truth)==attrs(g)
 for n in NAMES:
  assert all(np.array_equal(truth[n][k],d0[n][j])for k,j in [('P','P'),('T','T'),('UV','TU'),('N','TN')])
  assert all(np.array_equal(truth[n]['shapes'][k],d0[n]['shapes'][k])for k in KEYS)
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();rows={};ims={};neutral={}
 for y in YAWS:
  n={k:g[k]['P']for k in NAMES};neutral[y]=render(g,tex,n,center,span,y,T)
 for key in KEYS:
  td=truth['C_jacket']['shapes'][key];d=td[V];dq={}
  for a in ('A','B'):
   fn=fd/f'{key}-{a}-delta.npy';rec=fr['cases'][key][a];assert hf(fn)==rec['actualNativeDPFileSHA'];x=np.load(fn);assert ah(x)==rec['actualNativeDPArraySHA'];dq[a]=x
  union=(np.linalg.norm(d,axis=1)>.00005)|np.any(np.stack([np.linalg.norm(x,axis=1)>.00005 for x in dq.values()]),axis=0);truev=(np.linalg.norm(d,axis=1)>.00005);qual=bool(truev.sum()>=20 and np.linalg.norm(d,axis=1).max()>.0002);row={'actualSourceTargetDPSHA':ah(td),'actualTrueSourceTargetActiveMainV':int(truev.sum()),'actualTrueSourceTargetOutsideMainActiveV':int((np.linalg.norm(td,axis=1)>.00005).sum()-truev.sum()),'actualSourceTrueGeometryQualified':qual,'actualInheritedPhysical':{},'actualInheritedPhysicalIDs':{},'A':{},'B':{},'sourceViews':{}}
  for a,x in dq.items():row[a]={'activeUnion':stat((x-d)[union]),'wholeMain':stat(x-d),'ownerBlendActive':stat((x-d)[bb&union]),'bodyOnlyActive':stat((x-d)[~bb&union]),'physical':{},'transition':{},'views':{}}
  for w in (.5,1.):
   P={k:g[k]['P']+truth[k]['shapes'][key]*w for k in NAMES};base,ar=contacts(g,P,T);row['actualInheritedPhysical'][str(w)]={k:len(v)for k,v in base.items()};row['actualInheritedPhysicalIDs'][str(w)]={k:sorted(v)for k,v in base.items()}
   for a,x in dq.items():
    Q={k:v.copy()for k,v in P.items()};Q['C_jacket'][V]=p+x*w;assert all(np.array_equal(P[n],Q[n])for n in NAMES[:2]);rr,aq=contacts(g,Q,T);g0={k:{'source':len(base[k]),'candidate':len(v),'new':len(v-base[k]),'missing':len(base[k]-v),'newNativeIDs':sorted(v-base[k])}for k,v in rr.items()};valid=ar>1e-14;aratio=aq[valid]/ar[valid];g0['validSourceAreaRatioMin']=float(aratio.min());g0['validSourceAreaRatioMax']=float(aratio.max());row[a]['physical'][str(w)]=g0;row[a]['transition'][str(w)]=transition(P['C_jacket'],Q['C_jacket'],g['C_jacket'],E,Y)
  elig=[];P={k:g[k]['P']+truth[k]['shapes'][key]for k in NAMES}
  for y in YAWS:
   src=render(g,tex,P,center,span,y,T);n=neutral[y];ims[key,y,'N']=n;ims[key,y,'T']=src;rr=abs(src[0].astype(np.int16)-n[0].astype(np.int16)).max(2)>4;srcok=bool(rr.sum()>=100 and all(v['alphaNot255']==0 for v in src[3].values())and all(v['alphaNot255']==0 for v in n[3].values()))
   if srcok:elig.append(y)
   fn=dest/f'{key}-{y:+d}-source.png';Image.fromarray(src[0]).save(fn);row['sourceViews'][str(y)]={'actualSourceRGBSHA':hf(fn),'actualChangedSourcePixels':int(rr.sum()),'actualSourceVisibleJacketPixels':int(src[1].sum()),'actualSourceWinningAlpha':src[3],'qualified':srcok}
   for a,x in dq.items():
    Q={k:v.copy()for k,v in P.items()};Q['C_jacket'][V]=p+x;m=render(g,tex,Q,center,span,y,T);ims[key,y,a]=m;fn=dest/f'{key}-{y:+d}-{a}.png';Image.fromarray(m[0]).save(fn);zz=rr|(abs(m[0].astype(np.int16)-n[0].astype(np.int16)).max(2)>4)
    row[a]['views'][str(y)]={'actualRGBSHA':hf(fn),'actualCandidateWinningAlpha':m[3],'actualNativeMainVisibleMaskIoU':float((src[1]&m[1]).sum()/max(1,(src[1]|m[1]).sum())),'actualLocalChangedUnionRGBL1':float(abs(src[0].astype(np.int16)-m[0].astype(np.int16))[zz].mean()/255)if zz.any()else 0.,'actualAllLayerSilhouetteIoU':float((src[2]&m[2]).sum()/max(1,(src[2]|m[2]).sum()))}
  row['actualEligibleViewYaws']=elig;row['actualSourceQualified']=bool(qual and len(elig)>=3)
  for a,r in ((a,row[a])for a in ('A','B')):
   v=[r['views'][str(y)]for y in elig];r['actualMeanEligibleImageL1']=float(np.mean([x['actualLocalChangedUnionRGBL1']for x in v]))if v else None;r['actualMeanEligibleMainMaskIoU']=float(np.mean([x['actualNativeMainVisibleMaskIoU']for x in v]))if v else None;r['actualNovelOccurrences']={k:sum(x[k]['new']for x in r['physical'].values())for k in ('outerSelf','outerBody','outerInner','degenerate')}
   trans=r['transition'];gate={'sourceQualified':row['actualSourceQualified'],'nativeGeometry':r['wholeMain']['rmsMM']<=.7 and r['activeUnion']['rmsMM']<=1 and r['activeUnion']['p95MM']<=2,'nativeNoNovelPairsDeg':all(z==0 for z in r['actualNovelOccurrences'].values()),'actualAreaRatio':all(x['validSourceAreaRatioMin']>=.25 and x['validSourceAreaRatioMax']<=4 for x in r['physical'].values()),'actualTransitionEdgeAndDihedral':all(x['validEdgeCount']==x['edgeCount'] and x['validDihedralCount']==x['internalDihedralCount'] and x['edgeLogRatioP95']<=.2 and x['edgeLogRatioMax']<=.5 and x['actualSourceDihedralErrorP95Deg']<=10 and x['actualSourceDihedralErrorMaxDeg']<=25 for x in trans.values()),'actualNativeHeldImage':bool(v and all(all(x['alphaNot255']==0 for x in z['actualCandidateWinningAlpha'].values())for z in v)and r['actualMeanEligibleImageL1']<=.03 and r['actualMeanEligibleMainMaskIoU']>=.96),'nativeSourceAttrsAndSidecarExact':True}
   r['gates']=gate;r['absolutePass']=all(gate.values())
  rows[key]=row;print(key,'source active',row['actualTrueSourceTargetActiveMainV'],'qualified',row['actualSourceQualified'],[(a,row[a]['activeUnion']['rmsMM'],row[a]['actualNovelOccurrences'],row[a]['actualMeanEligibleImageL1'],row[a]['absolutePass'])for a in ('A','B')],flush=True)
 elig=[r for r in rows.values()if r['actualSourceQualified']];avg={a:float(np.mean([r[a]['activeUnion']['rmsMM']for r in elig]))if elig else None for a in ('A','B')};gain=1-avg['B']/avg['A']if avg['A'] is not None and avg['A']>1e-12 else None
 gs={'twoQualified':len(elig)>=2,'meanActiveGain20PercentAnd02MM':bool(gain is not None and gain>=.2 and avg['A']-avg['B']>=.2),'perCaseNativeNoninferior':bool(elig and all(r['B']['activeUnion']['rmsMM']<=r['A']['activeUnion']['rmsMM']+.2 for r in elig)),'physicalFamiliesNonincreasingAndNoDegenerate':all(sum(r['B']['actualNovelOccurrences'][k]for r in rows.values())<=sum(r['A']['actualNovelOccurrences'][k]for r in rows.values())for k in ('outerSelf','outerBody','outerInner'))and all(r['B']['actualNovelOccurrences']['degenerate']==0 for r in rows.values()),'absolutePassNoninferior':sum(r['B']['absolutePass']for r in rows.values())>=sum(r['A']['absolutePass']for r in rows.values()),'heldImageNoninferior':bool(elig and np.mean([r['B']['actualMeanEligibleImageL1']-r['A']['actualMeanEligibleImageL1']for r in elig])<=.005 and np.mean([r['B']['actualMeanEligibleMainMaskIoU']-r['A']['actualMeanEligibleMainMaskIoU']for r in elig])>=-.01),'actualTransitionNoninferior':all(r['B']['transition'][w]['edgeLogRatioP95']<=r['A']['transition'][w]['edgeLogRatioP95']+.05 and r['B']['transition'][w]['actualSourceDihedralErrorP95Deg']<=r['A']['transition'][w]['actualSourceDihedralErrorP95Deg']+5 for r in rows.values()for w in ('0.5','1.0'))}
 boards={k:board(out,ims,rows,k)for k in ('actual','local mask')};res={'actualNativeCandidateFreezeSHA':hf(fd/'freeze.json'),'actualOriginalSourceIndependentDecoderExact':True,'actualFixedTransitionEdgeCount':len(E),'actualFixedTransitionDihedralCount':len(Y),'actualCases':rows,'relative':{'gates':gs,'pass':all(gs.values()),'actualQualifiedKeys':len(elig),'meanActiveRMSMM':avg,'gain':gain,'absolutePassCount':{a:sum(r[a]['absolutePass']for r in rows.values())for a in ('A','B')}},'actualBoardsSHA':boards,'elapsedS':time.monotonic()-start,'scope':'Actual native outer main source field sidecar, original author reference independent true native source, known actual body and inner contexts; no runtime/whole garment source edit or e6 retune.'}
 wr(out/'result.json',res);print('actual result SHA',hf(out/'result.json'),res['relative'])
if __name__=='__main__':main()
