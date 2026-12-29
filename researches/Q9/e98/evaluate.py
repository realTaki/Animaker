"""Independent source-author held geometry, local visible pixels and strict physical diagnostics, after A/B freeze."""
from model import *
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import resource,time,subprocess
D=Path(__file__).resolve().parent
def stat(d):
 x=np.linalg.norm(d,axis=1)*1000
 return {'V':int(len(x)),'RMSMM':float(np.sqrt(np.mean(x*x)))if len(x)else None,'p95MM':float(np.percentile(x,95))if len(x)else None,'maxMM':float(x.max())if len(x)else None}
def normals(p,F):
 t=p[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);z=np.linalg.norm(v,axis=1);return np.divide(v,z[:,None],out=np.zeros_like(v),where=z[:,None]>1e-14),z
def phys(p,F,sel,base_n,base_z):
 n,z=normals(p,F);pairs=exact(p,F,sel)
 return {'strict':set(map(tuple,pairs.tolist())),'degenerate':set(map(int,np.flatnonzero((z<=1e-14)&sel))),'flip':set(map(int,np.flatnonzero(sel&(z>1e-14)&(base_z>1e-14)&(np.einsum('ij,ij->i',n,base_n)<0))))}
def rel(a,b):return {k:{'reference':len(v),'candidate':len(b[k]),'new':len(b[k]-v),'removed':len(v-b[k]),'newNativeIDs':sorted(b[k]-v)}for k,v in a.items()}
def edgebound(P,F,L):
 E=collections.defaultdict(list)
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,1)):E[tuple(sorted((int(a),int(b))))].append(i)
 eo=[]
 for (a,b),ids in E.items():
  if len(ids)!=2 or not(L[a]or L[b]):continue
  m=P[[a,b]].mean(0)
  if min(abs(m[0]-.035),abs(m[0]-.185),abs(m[1]-1.044),abs(m[1]-1.177))<=.007:eo.append(ids)
 return np.asarray(eo,dtype=int).reshape(-1,2)
def angles(p,F,e):
 n,z=normals(p,F);a,b=e.T;ok=(z[a]>1e-14)&(z[b]>1e-14);h=np.full(len(e),np.nan);h[ok]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[a[ok]],n[b[ok]]),-1,1)));return h
def boundary(p,F,e,base):
 a=angles(p,F,e);ok=np.isfinite(a)&np.isfinite(base);q=abs(a[ok]-base[ok]);return {'validNativeEdges':int(ok.sum()),'newUndefinedEdges':int((np.isfinite(base)&~np.isfinite(a)).sum()),'p95ChangeDeg':float(np.percentile(q,95))if len(q)else None,'maxChangeDeg':float(q.max())if len(q)else None}
def seamgap(p,gs):
 return float(max((np.linalg.norm(p[x,None]-p[None,x],axis=2).max()*1000 for x in gs),default=0.))
def render(p,F,k):
 C=cam(k);h,_,depth=raster(C(p),F,C.size,one_sided=False);im=clay(p,F,h,C);return h,depth,im
def held(a,b,sel):
 v=(a[0]>=0)&sel[np.maximum(a[0],0)];w=(b[0]>=0)&sel[np.maximum(b[0],0)];i=v&w;u=v|w
 return {'sourceSelectedVisiblePx':int(v.sum()),'candidateSelectedVisiblePx':int(w.sum()),'commonSelectedPixels':int(i.sum()),'localIoU':float(i.sum()/u.sum())if u.any()else None,'commonDepthMAEMM':float(np.mean(abs(a[1][i]-b[1][i]))*1000)if i.any()else None}
def averaged(rows):
 vals=list(rows.values());i=[x['localIoU']for x in vals];d=[x['commonDepthMAEMM']for x in vals]
 return {'n':len(vals),'all5With100Common':len(vals)==5 and all(x['commonSelectedPixels']>=100 for x in vals),'meanIoU':None if any(v is None for v in i)else float(np.mean(i)),'minIoU':None if any(v is None for v in i)else float(min(i)),'meanDepthMAEMM':None if any(v is None for v in d)else float(np.mean(d))}
def train_reproduce(g,p,target):
 try:
  o=observe(*[obs_mask(g,p,k)[0]for k in TRAIN]);v=(np.asarray(o['actualObservedValuesM'])-np.asarray(target['actualObservedValuesM']))*1000;return {'actualSupportsQualified':True,'MAEMM':float(abs(v).mean()),'maxMM':float(abs(v).max()),'actualErrorsMM':v.tolist()}
 except AssertionError as e:return {'actualSupportsQualified':False,'MAEMM':None,'maxMM':None,'reason':str(e)}
def board(ims,p):
 n=240;cols=('T','N','A','B');keys=[('train',TRAIN[0]),('train',TRAIN[1]),('held',HELD[0]),('held',HELD[1]),('held',HELD[2])]
 b=Image.new('RGB',(4*(n+6)+12,64+len(keys)*(n+29)),'#edf2f7');d=ImageDraw.Draw(b);font=lambda z:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',z)
 d.text((7,5),'Akane original native shoulder | actual source and matched four-control local profiles',font=font(19),fill='#263546')
 for j,k in enumerate(cols):d.text((8+j*(n+6),36),{'T':'Author target','N':'Original neutral','A':'Spatial support','B':'Native ownership support'}[k],font=font(16),fill='#263546')
 for i,(a,k) in enumerate(keys):
  y=62+i*(n+29);d.text((8,y),f'{a}: yaw {k[0]}, pitch {k[1]}',font=font(14),fill='#263546')
  for j,z in enumerate(cols):b.paste(Image.fromarray(ims[a,k,z]).resize((n,n),Image.Resampling.LANCZOS),(6+j*(n+6),y+22))
 b.save(p,quality=92)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);s=time.monotonic()
 q=json.loads((D/'neutral-qualification.json').read_text());obs=json.loads((D/'observations/acquisition.json').read_text());fr=json.loads((D/'frozen/freeze.json').read_text())
 assert fr['protocolSHA']==hf(D/'protocol.md')and fr['actualSourceAcquisitionSHA']==hf(D/'observations/acquisition.json')and fr['actualTargetFieldNeverRequestedByFit'] and fr['actualTargetTruthHashNeverOpenedByFit']
 g=load(raw(),True);assert attrs(g)==q['actualOriginalNativeAttrs']==fr['actualOriginalNativeAttrs']
 td=g['truth']['Shoulder_Slim'];truth=json.loads((D/'truth-private/actual-author-field-hash.json').read_text());assert ah(td)==truth['actualAuthorFieldSHA'] and truth['sourceAcquisitionSHA']==hf(D/'observations/acquisition.json')
 P,F=g['P'],g['T'];L,C,O=domains(g);sel=L[F].any(1);A,B,owner,gs=fields(g);v={}
 for k in ('A','B'):
  p=D/'frozen'/f'{k}-positions.npy';r=fr['arms'][k];assert hf(p)==r['actualNativePositionFileSHA'];a=np.load(p);assert ah(a)==r['actualNativePositionArraySHA']and np.array_equal(a[:,0],P[:,0])and np.array_equal(a[~L],P[~L]);v[k]=a
 act=np.linalg.norm(td[:,1:],axis=1)>.00005
 for a in v.values():act|=np.linalg.norm((a-P)[:,1:],axis=1)>.00005
 assert (C&act).any() and (L&act).any()
 out=D/'evaluated';out.mkdir(exist_ok=False);(out/'figures').mkdir();(out/'masks').mkdir()
 E=edgebound(P,F,L);bn,bz=normals(P,F);baseangles=angles(P,F,E);base=phys(P,F,sel,bn,bz)
 dose={};runtimes={}
 for t in (.5,1.):
  st=time.monotonic();values={'N':P,'T':P+t*td}|{k:P+t*(a-P)for k,a in v.items()};true=values['T'];source=phys(true,F,sel,bn,bz)
  rec={}
  for k,a in values.items():
   dis=a-true;rr={'coreActiveYZ':stat(dis[C&act][:,1:]),'localActiveYZ':stat(dis[L&act][:,1:]),'coreActiveXYZ':stat(dis[C&act]),'localActiveXYZ':stat(dis[L&act]),'maxCoincidentGapMM':seamgap(a,gs),'boundary':boundary(a,F,E,baseangles)}
   physical=base if k=='N'else source if k=='T'else phys(a,F,sel,bn,bz)
   rr['physicalRelativeAuthor']=rel(source,physical);rr['physicalRelativeNeutral']=rel(base,physical);rec[k]=rr
  dose[str(t)]=rec;runtimes[str(t)]=time.monotonic()-st
 vals={'T':P+td,'N':P}|v;ims={};held_rows={k:{}for k in ('N','A','B')}
 for k in TRAIN:
  for a,p in vals.items():
   _,h,_=obs_mask(g,p,k);im=clay(p,F[O],h,cam(k));ims['train',k,a]=im;Image.fromarray(im).save(out/'figures'/f'train-{k[1]}-{a}.png')
 for k in HELD:
  r={a:render(p,F,k)for a,p in vals.items()}
  f=f'{k[0]}-{k[1]}'
  for a,rs in r.items():
   h=rs[0];m=(h>=0)&sel[np.maximum(h,0)];Image.fromarray(m.astype('u1')*255).save(out/'masks'/f'held-{f}-{a}.png');im=rs[2];ims['held',k,a]=im;Image.fromarray(im).save(out/'figures'/f'held-{f}-{a}.png')
   if a!='T':held_rows[a][f]=held(r['T'],rs,sel)
 ha={k:averaged(a)for k,a in held_rows.items()}
 tm={k:train_reproduce(g,p,obs['actualTargetObservation'])for k,p in vals.items() if k!='T'}
 R=dose['1.0'];B0=R['N']
 def rms(k,f):return R[k][f]['RMSMM']
 def physnew(k,t):return sum(v['new']for v in dose[str(t)][k]['physicalRelativeAuthor'].values())
 def validnum(x):return x is not None and np.isfinite(x)
 def gate(k):
  f=fr['arms'][k];q=tm[k];h=ha[k];z=R[k];g0=bool(f['actualConverged'] and f['actualParameterWithinBounds'] and f['actualMaxNativeDisplacementMM']<=30)
  z5=h['all5With100Common'] and validnum(h['meanIoU'])and h['meanIoU']>=.95 and h['minIoU']>=.90
  z6=validnum(h['meanDepthMAEMM'])and validnum(ha['N']['meanDepthMAEMM'])and h['meanDepthMAEMM']<=2.5 and h['meanDepthMAEMM']<=ha['N']['meanDepthMAEMM']
  return {'boundsAndNativeExact':g0,'actualObservedSupport':bool(q['actualSupportsQualified'] and q['MAEMM']<=.75 and q['maxMM']<=2.),'coreActive':bool(rms(k,'coreActiveYZ')<=3 and rms(k,'coreActiveYZ')<=.7*rms('N','coreActiveYZ') and rms(k,'coreActiveXYZ')<=rms('N','coreActiveXYZ')),'localActive':bool(rms(k,'localActiveYZ')<=.85*rms('N','localActiveYZ')and rms(k,'localActiveXYZ')<=rms('N','localActiveXYZ')),'heldLocalMask':bool(z5),'heldCommonDepth':bool(z6),'sourceRelativePhysical':all(physnew(k,t)==0 and dose[str(t)][k]['maxCoincidentGapMM']<=.01 for t in (.5,1.)),'boundary':all(dose[str(t)][k]['boundary']['newUndefinedEdges']==0 and validnum(dose[str(t)][k]['boundary']['p95ChangeDeg']) and dose[str(t)][k]['boundary']['p95ChangeDeg']<=5 for t in (.5,1.))}
 gt={k:gate(k)for k in ('A','B')}
 cp={'core10pct':rms('B','coreActiveYZ')<=.9*rms('A','coreActiveYZ'),'localNoWorse':rms('B','localActiveYZ')<=rms('A','localActiveYZ'),'observedNoninferior':tm['A']['MAEMM'] is not None and tm['B']['MAEMM']is not None and tm['B']['MAEMM']<=tm['A']['MAEMM']+.1,'heldIoUNoninferior':ha['A']['meanIoU']is not None and ha['B']['meanIoU']is not None and ha['B']['meanIoU']>=ha['A']['meanIoU']-.01,'heldDepthNoninferior':ha['A']['meanDepthMAEMM']is not None and ha['B']['meanDepthMAEMM']is not None and ha['B']['meanDepthMAEMM']<=ha['A']['meanDepthMAEMM']+.2,'physicalNoExtra':all(all(set(map(str,dose[str(t)]['B']['physicalRelativeAuthor'][k]['newNativeIDs']))<=set(map(str,dose[str(t)]['A']['physicalRelativeAuthor'][k]['newNativeIDs'])) for k in ('strict','degenerate','flip'))for t in (.5,1.)),'boundaryNoninferior':all(dose[str(t)]['B']['boundary']['p95ChangeDeg'] is not None and dose[str(t)]['A']['boundary']['p95ChangeDeg']is not None and dose[str(t)]['B']['boundary']['p95ChangeDeg']<=dose[str(t)]['A']['boundary']['p95ChangeDeg']+1 for t in (.5,1.))}
 cp={k:bool(z)for k,z in cp.items()};board(ims,out/'actual-shoulder-profile-board.jpg')
 tt=np.flatnonzero(np.linalg.norm(td,axis=1)>.00005);
 truthScope={'originalAuthorNonzeroAbove0_05MM':int(len(tt)),'outsideLocalAuthorActiveXYZRows':int((~L&(np.linalg.norm(td,axis=1)>.00005)).sum()),'localAuthorXAbove0_05MM':int((L&(abs(td[:,0])>.00005)).sum()),'localTrueXActiveMM':stat(td[L&act][:,:1]),'outsideOriginalAuthorXYZActiveMM':stat(td[(~L)&(np.linalg.norm(td,axis=1)>.00005)]),'localActiveUnionV':int((L&act).sum()),'coreActiveUnionV':int((C&act).sum())}
 rr={'actualSourceFBXSHA':sha(raw()),'actualAuthorFieldSHA':ah(td),'protocolSHA':hf(D/'protocol.md'),'candidateFreezeSHA':hf(D/'frozen/freeze.json'),'actualTrain':tm,'actualSourceAuthorUnmodeled':truthScope,'actualDosePhysicalGeometry':dose,'actualHeld':held_rows,'actualHeldAggregate':ha,'actualAbsoluteGates':gt,'actualComparativeGates':cp,'actualAbsolutePasses':{k:sum(z.values())for k,z in gt.items()},'actualComparativePasses':sum(cp.values()),'actualRecommendB':bool(all(gt['B'].values())and all(cp.values())),'actualBoardSHA':hf(out/'actual-shoulder-profile-board.jpg'),'actualFigures':{str(p.relative_to(out)):hf(p)for p in list((out/'figures').iterdir())+list((out/'masks').iterdir())},'physicalStageS':runtimes,'elapsedS':time.monotonic()-s,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'One original actual native author endpoint and linear half diagnostic, source neutral + fixed geometric vs native ownership support. Native source unchanged, private POSITION sidecar only. No runtime/engine/full-body claim.'}
 wr(out/'result.json',rr);print('gates',gt,cp,'shape',truthScope,'held',ha,'train',tm,'elapsed',rr['elapsedS'],'peakKiB',rr['processMaxRSSKiB'],flush=True)
 print('core/local active YZ RMS',[(k,rms(k,'coreActiveYZ'),rms(k,'localActiveYZ'))for k in ('N','A','B')],flush=True)
 print('source-relative physical',[(t,k,{a:b['new']for a,b in d[k]['physicalRelativeAuthor'].items()},d[k]['boundary']['p95ChangeDeg'])for t,d in dose.items()for k in ('N','A','B')],flush=True)
if __name__=='__main__':main()
