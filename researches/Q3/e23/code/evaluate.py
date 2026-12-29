"""Post-freeze true source/held evaluator, actual known source only."""
import os
from pathlib import Path
import sys,json,time,ast,hashlib,collections
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.stats import qmc
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay,visible_edges,part_colours
from strict_crossing_gate import exact,cross_exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
z=ast.parse(Path(os.environ['ANIMAKE_EAR_EVAL_SOURCE']).read_text());exec(compile(ast.Module(body=[a for a in z.body if isinstance(a,ast.FunctionDef)and a.name in {'closest','areas','sample','stats'}],type_ignores=[]),'exact_previous_surface_helpers','exec'))
def camera(c,y,p):
 return Camera(c['target_m'],c['picture_height_m'],y,p,tuple(reversed(c['pixels'])))
def subset(P,T):
 u=np.unique(T);return P[u],np.searchsorted(u,T)
def normal(P,I):
 t=P[I];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)
def image(P,I,c):
 h,_,d=raster(c(P),I,c.size,one_sided=False);return h,d
def overlap_mask(masks,ids,selected):
 count=masks.sum(0);selected_mask=masks[selected].any(0)
 inner=np.zeros_like(ids,dtype=bool)
 for i in range(masks.shape[0]):inner|=binary_erosion(ids==i+1)&masks[i]
 return (count>=2)&selected_mask&inner
def compose(N,L,n,lab):
 ahead=np.isfinite(n)&((n>N)|((n==N)&((L==0)|(lab<L))))
 return np.where(ahead,n,N),np.where(ahead,lab,L)
def iou(a,b):
 z=(a|b).sum();return float((a&b).sum()/z)if z else None
def metric(a,za,na,b,zb,nb):
 q=a>=0;r=b>=0;u=q&r;ea=q&~binary_erosion(q);eb=r&~binary_erosion(r)
 if not u.any()or not ea.any()or not eb.any():return {'IoU':iou(q,r),'contourPx':None,'commonPx':int(u.sum()),'depthMm':None,'normalDeg':None}
 dd=.5*(distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean());x=na[a[u]];y=nb[b[u]]
 return {'IoU':iou(q,r),'contourPx':float(dd),'commonPx':int(u.sum()),'depthMm':float(abs(za[u]-zb[u]).mean()*1000),'normalDeg':float(np.degrees(np.arccos(np.clip((x*y).sum(1),-1,1))).mean())}
def add_scene(K):
 Ps=[];Is=[];Ls=[];o=0
 for p,t,lab in K:
  Ps.append(p);Is.append(t+o);Ls.append(np.full(len(t),lab,int)if np.isscalar(lab)else lab);o+=len(p)
 return np.vstack(Ps),np.vstack(Is),np.concatenate(Ls)
def nearest_pair_tri(A,FA,B,FB):
 # Safe AABB prefilter; returns global face index in each supplied primitive.
 if np.any(A[FA].min((0,1))>B[FB].max((0,1)))or np.any(B[FB].min((0,1))>A[FA].max((0,1))):return np.zeros((0,2),int)
 aa=A[FA];bb=B[FB];a=(aa.max(1)>=bb.min((0,1))).all(1)&(aa.min(1)<=bb.max((0,1))).all(1);b=(bb.max(1)>=aa.min((0,1))).all(1)&(bb.min(1)<=aa.max((0,1))).all(1)
 if not a.any()or not b.any():return np.zeros((0,2),int)
 return cross_exact(A,FA,B,FB,selected_a=a,selected_b=b)
def cut_root_band(P,I,s):
 # Clip by observed signed-y fraction <=.05 (includes endpoint protruding <1 raster px).
 y0=s[0][1];y1=s[-1][1];V=[];T=[]
 for t in P[I]:
  f=(t[:,1]-y0)/(y1-y0)-.05;p=[]
  for j in range(3):
   k=(j+1)%3
   if f[j]<=0:p.append(t[j])
   if (f[j]<0 and f[k]>0)or(f[j]>0 and f[k]<0):p.append(t[j]+(t[k]-t[j])*(-f[j]/(f[k]-f[j])))
  if len(p)>=3:
   o=len(V);V.extend(p);T.extend([[o,o+j,o+j+1]for j in range(1,len(p)-1)])
 if not T:return None
 p=np.asarray(V);i=np.asarray(T,int);return p,i
def segments_min(A,B):
 # Exact closest between finite edge segments via interior line solution and all endpoint projections.
 a,b=A[:,0],A[:,1];c,d=B[:,0],B[:,1];u=b-a;v=d-c;w=a[:,None]-c[None];uu=(u*u).sum(1)[:,None];vv=(v*v).sum(1)[None];uv=u@v.T;uw=np.einsum('ni,nmi->nm',u,w);vw=np.einsum('mi,nmi->nm',v,w);den=uu*vv-uv*uv
 x=np.divide(uv*vw-vv*uw,den,out=np.zeros_like(den),where=den>1e-30);y=np.divide(uu*vw-uv*uw,den,out=np.zeros_like(den),where=den>1e-30)
 m=(den>1e-30)&(x>=0)&(x<=1)&(y>=0)&(y<=1);val=np.linalg.norm(w+x[:,:,None]*u[:,None]-y[:,:,None]*v[None],axis=-1);best=float(val[m].min())if m.any()else float('inf')
 for p in (a,b):
  w0=p[:,None]-c[None];g=np.clip(np.divide(np.einsum('mi,nmi->nm',v,w0),vv,out=np.zeros((len(A),len(B))),where=vv>0),0,1);best=min(best,float(np.linalg.norm(w0-g[:,:,None]*v[None],axis=-1).min()))
 for p in (c,d):
  w0=p[None]-a[:,None];g=np.clip(np.divide(np.einsum('ni,nmi->nm',u,w0),uu,out=np.zeros((len(A),len(B))),where=uu>0),0,1);best=min(best,float(np.linalg.norm(w0-g[:,:,None]*u[:,None],axis=-1).min()))
 return best
def root_band_gap(P,I,s,H,HI):
 q=cut_root_band(P,I,s)
 if q is None:return None
 p,t=q;p,t=subset(p,t)
 # First exact vertex-face upper bound, then all potentially closer context triangles by closed AABB.
 dd=closest(p,H,HI)[2];best=float(dd.min());tri=H[HI];lo=p.min(0)-best-1e-12;hi=p.max(0)+best+1e-12
 keep=(tri.max(1)>=lo).all(1)&(tri.min(1)<=hi).all(1);h,j=subset(H,HI[keep]);assert len(j)
 if len(nearest_pair_tri(p,t,h,j)):return 0.
 best=min(best,float(closest(h,p,t)[2].min()))
 if best<=1e-12:return 0.
 ed=lambda q,f:q[np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1),axis=0)]
 a,b=ed(p,t),ed(h,j)
 for i in range(0,len(a),64):
  best=min(best,segments_min(a[i:i+64],b))
 return best*1000
def board(rows,path,title,sub,cols=('Source','A','B')):
 # Actual geometry only, equal camera/crop within each row.
 size=330;h=354;im=Image.new('RGB',(size*len(cols),h*len(rows)+66),'#eeeae2');dr=ImageDraw.Draw(im);ft='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(ft,20);sm=ImageFont.truetype(ft,14)
 dr.text((8,4),title,font=F,fill='#243951');dr.text((8,33),sub,font=sm,fill='#243951')
 for i,(lab,imgs)in enumerate(rows):
  for k,name in enumerate(cols):
   img=Image.fromarray(imgs[name]).resize((size,size));im.paste(img,(k*size,66+i*h));dr.text((k*size+5,66+i*h+size+2),f'{name} | {lab}',font=sm,fill='#243951')
 im.save(path,quality=92)
def main():
 st=time.monotonic();fr=json.loads((D/'candidate-freeze.json').read_text());assert fr['beforeHeldTrueGeometry'] and sha(D/'fit-receipt.json')==fr['fitReceiptSHA']
 for k,h in fr['candidateFiles'].items():assert sha(D/'private-candidates'/k)==h
 obs=json.loads((D/'observations/controls.json').read_text());acq=json.loads((D/'acquisition-receipt.json').read_text());fit=json.loads((D/'fit-receipt.json').read_text());assert sha(D/'private-truth/source-native.npz')==acq['privateSourceTruthSHA']
 nt=np.load(D/'private-truth/source-native.npz');fx=np.load(D/'private-host/fixed-context.npz');P0,T0,L0=[nt[k]for k in ('P','I','labels')];H,HI,HL,HF=[fx[k]for k in ('P','I','labels','sourceTriangleIDs')];names=obs['selectedNames'];ids=obs['selectedIDs'];allnames=obs['sourceLabels'];sid=set(ids);idx={lab:k for k,lab in enumerate(ids)};stations=[np.asarray(a['stations'])for a in obs['lockObservations']]
 assert np.array_equal(H[HI],P0[T0[HF]])and np.array_equal(HL,L0[HF])
 truth={lab:subset(P0,T0[L0==lab])for lab in range(1,len(allnames)+1)}
 N0={lab:normal(*q)for lab,q in truth.items()if lab in sid}
 Cand={};Ns={}
 for arm in ('A','B'):
  s=np.load(D/'private-candidates'/f'{arm}.npz');Cand[arm]={lab:(s['P'][k],s['I'][k])for k,lab in enumerate(ids)};Ns[arm]={lab:normal(*q)for lab,q in Cand[arm].items()}
 scene={'Source':(P0,T0,L0)}
 for arm in ('A','B'):scene[arm]=add_scene([(H,HI,HL),*[(p,t,lab)for lab,(p,t)in Cand[arm].items()]])
 cams=[(37.5,0),(-37.5,0),(112.5,0),(-112.5,0),(157.5,0),(-157.5,0),(55,25),(-95,-25)]
 O=D/'private-held';O.mkdir(mode=0o700)
 views=[];per={name:{a:[]for a in ('A','B')}for name in names};saved={}
 def global_eval(c,keep=False):
  M=[];hit0,z0=image(P0,T0,c);visible=np.zeros(c.size,np.int16);visible[hit0>=0]=L0[hit0[hit0>=0]]
  for lab in range(1,27):
   h,_=image(*truth[lab],c);M.append(h>=0)
  masks=np.array(M);sourceHair=masks.any(0);sourceSel=np.isin(visible,ids);o=overlap_mask(masks,visible,np.asarray(ids)-1)
  fh,fd=image(H,HI,c);fl=np.zeros(c.size,np.int16);fl[fh>=0]=HL[fh[fh>=0]];fixedHair=np.any(masks[~np.isin(np.arange(1,27),ids)],0)
  out={};maps={'Source':visible}
  for arm in ('A','B'):
   dd=fd.copy();ll=fl.copy();hair=fixedHair.copy()
   for lab,(p,t)in Cand[arm].items():
    h,z=image(p,t,c);hair|=h>=0;dd,ll=compose(dd,ll,z,lab)
   q=np.isin(ll,ids);out[arm]={'fullHairIoU':iou(sourceHair,hair),'visibleSelectedUnionIoU':iou(sourceSel,q),'overlapMismatchFraction':float(np.mean((ll!=visible)[o]))if o.any()else None,'perID':{allnames[lab-1]:{'IoU':iou(visible==lab,ll==lab),'sourceVisiblePx':int((visible==lab).sum()),'candidateVisiblePx':int((ll==lab).sum())}for lab in ids}};maps[arm]=ll
  return out,{'sourceGlobalMask':sourceHair,'sourceVisibleIDs':visible,'overlap':o,'visibleMaps':maps}
 for y,e in cams:
  c=camera(obs['globalCameras'][0],y,e);g,m=global_eval(c);local={}
  assert int(m['overlap'].sum())>=100
  for lab in ids:
   k=idx[lab];name=names[k];q,t=truth[lab];ca=camera(obs['lockObservations'][k]['cameras'][0],y,e);h,z=image(q,t,ca);local[name]={}
   for arm in ('A','B'):
    hh,zz=image(*Cand[arm][lab],ca);r=metric(h,z,N0[lab],hh,zz,Ns[arm][lab]);per[name][arm].append(r);local[name][arm]=r
  fn=O/f'global_y{y:+g}_e{e:+g}.npz';np.savez(fn,sourceMask=m['sourceGlobalMask'],sourceIDs=m['sourceVisibleIDs'],overlap=m['overlap'])
  views.append({'yaw':y,'pitch':e,'sourceOverlapPx':int(m['overlap'].sum()),'actualHeldGlobalSourceSHA':sha(fn),'global':g,'isolated':local})
  print('held',y,e,'ov',int(m['overlap'].sum()),[(a,round(g[a]['fullHairIoU'],3),round(g[a]['visibleSelectedUnionIoU'],3),round(g[a]['overlapMismatchFraction'],3))for a in ('A','B')],flush=True)
 spatial={}
 for lab in ids:
  name=allnames[lab-1];p,t=truth[lab];a=sample(p,t,4096);spatial[name]={}
  for arm in ('A','B'):
   q,i=Cand[arm][lab];b=sample(q,i,4096);d0=closest(a,q,i)[2]*1000;d1=closest(b,p,t)[2]*1000;spatial[name][arm]={'actualSamplesEach':4096,'directionalP95Mm':[float(np.quantile(d,.95))for d in (d0,d1)],'meanDirectionalP95Mm':float((np.quantile(d0,.95)+np.quantile(d1,.95))*.5),'symmetricRMSMm':float(np.sqrt((np.mean(d0*d0)+np.mean(d1*d1))*.5))}
 print('true spatial complete',flush=True)
 # True original native label contacts, original triangle IDs retained separately, fixed-only exact category contacts.
 sourceRows=[];fixedRows=[];internal={};allids=list(truth);ori={lab:np.flatnonzero(L0==lab)for lab in allids}
 def of(P,I,lab):
  s=stations[idx[lab]];return (P[I].mean(1)[:,1]-s[0][1])/(s[-1][1]-s[0][1])>.15
 for j,lab in enumerate(allids):
  a,ta=truth[lab]
  if lab not in sid:
   same=exact(a,ta,np.ones(len(ta),bool));internal[allnames[lab-1]]=int(len(same));fixedRows.extend([('self '+allnames[lab-1], 'self '+allnames[lab-1],int(ori[lab][u]),int(ori[lab][v]))for u,v in same])
  for bLab in allids[j+1:]:
   b,tb=truth[bLab];pairs=nearest_pair_tri(a,ta,b,tb)
   if not len(pairs):continue
   if lab in sid or bLab in sid:
    x=of(a,ta,lab)if lab in sid else np.ones(len(ta),bool);y=of(b,tb,bLab)if bLab in sid else np.ones(len(tb),bool)
    sourceRows.extend([(allnames[lab-1],allnames[bLab-1],int(ori[lab][u]),int(ori[bLab][v]),bool(x[u]and y[v]))for u,v in pairs])
   else:fixedRows.extend([(allnames[lab-1],allnames[bLab-1],int(ori[lab][u]),int(ori[bLab][v]))for u,v in pairs])
  print('source contact label',allnames[lab-1],len(sourceRows),len(fixedRows),flush=True)
 def count(rows):
  cats=collections.Counter();off=collections.Counter()
  for a,b,u,v,isoff in rows:
   k='|'.join(sorted((a,b)));cats[k]+=1;off[k]+=int(isoff)
  return {'total':len(rows),'offroot':int(sum(off.values())),'categories':dict(cats),'offrootCategories':dict(off),'actualNativePairIdentities':rows}
 sr=count(sourceRows);fixedCat=collections.Counter('|'.join(sorted((a,b)))for a,b,u,v in fixedRows)
 native={'sourceSelectedContacts':sr,'fixedOnlyTotalIncludingInternal':len(fixedRows),'fixedOnlyCategories':dict(fixedCat),'fixedOnlyInternal':internal,'fixedOnlyActualNativePairIdentities':fixedRows}
 savej(D/'native-contact-receipt.json',native)
 print('actual source contacts',sr['offroot'],sr['total'],'fixed',len(fixedRows),flush=True)
 # Root-band source/candidate exact triangle minimum to known fixed hair and Body under fixed y-band clipping.
 root={};HH=HI[(HL<=26)|(HL==allnames.index('Body')+1)]
 for lab in ids:
  name=allnames[lab-1];s=stations[idx[lab]];r={'sourceBandGapMm':root_band_gap(*truth[lab],s,H,HH)}
  for arm in ('A','B'):r[arm+'BandGapMm']=root_band_gap(*Cand[arm][lab],s,H,HH)
  root[name]=r
  print('true root-band gap',name,r,flush=True)
 # Exact clear group comparison on all held rows, per-lock and global; undefined metrics are fail, never omitted silently.
 def avg(rows,k):
  a=[r[k]for r in rows];return float(np.mean(a))if all(x is not None for x in a)else None
 held={}
 for name in names:
  s=stations[names.index(name)];length=float(np.linalg.norm(np.diff(s[:,:3],axis=0),axis=1).sum()*1000);held[name]={'observedArcLengthMm':length}
  for arm in ('A','B'):
   r=per[name][arm];held[name][arm]={k:avg(r,k)for k in ('IoU','contourPx','depthMm','normalDeg')};held[name][arm].update(spatial[name][arm])
 global_mean={a:{k:avg([v['global'][a]for v in views],k)for k in ('fullHairIoU','visibleSelectedUnionIoU','overlapMismatchFraction')}for a in ('A','B')}
 fa=fit['arms']['A'];fb=fit['arms']['B'];a=fa['contact'];b=fb['contact'];anchor=np.array([obs['sourceAssistedRootAnchors'][n]['qualified']for n in names]);ar=np.array(fa['rootToAnchorsMm']);br=np.array(fb['rootToAnchorsMm']);am,bm=global_mean['A'],global_mean['B']
 def le(x,y,margin=0):return bool(x is not None and y is not None and x<=y+margin+1e-12)
 def ge(x,y,margin=0):return bool(x is not None and y is not None and x>=y-margin-1e-12)
 perG={}
 for name,q in held.items():
  u,v=q['A'],q['B'];perG[name]={'IoU':ge(v['IoU'],u['IoU'],.02),'contour':le(v['contourPx'],u['contourPx'],.5),'depth':le(v['depthMm'],u['depthMm'],.5),'normal':le(v['normalDeg'],u['normalDeg'],1),'trueP95':le(v['meanDirectionalP95Mm'],u['meanDirectionalP95Mm'],.5)}
 G={'offrootStrictReduction25pct':b['offroot']<=.75*a['offroot'],'totalStrictNonincrease':b['total']<=a['total'],'noNewContactCategoryVsA':not(set(b['categories'])-set(a['categories'])),'heldOrderMismatchReduction10pct':le(bm['overlapMismatchFraction'],.9*am['overlapMismatchFraction']),'fullHairIoUNoninferior':ge(bm['fullHairIoU'],am['fullHairIoU'],.01),'visibleSelectedUnionIoUNoninferior':ge(bm['visibleSelectedUnionIoU'],am['visibleSelectedUnionIoU'],.01),'allPerLockNoninferiority':all(all(q.values())for q in perG.values()),'anchoredRootMeanAndIndividual':float(br[anchor].mean())<=float(ar[anchor].mean())+1e-12 and bool((br[anchor]<=ar[anchor]+.5+1e-12).all()),'frontSpreadGate':fb['frontRootMaxSpreadMm']<=(.75*fa['frontRootMaxSpreadMm'] if fa['frontRootMaxSpreadMm']>.5 else .5)+1e-12,'geometryExportBoth':all(fit['arms'][r]['export']['standardSelectedP_I_UVReadback']and fit['arms'][r]['exactTipI'] for r in ('A','B'))}
 absolute={}
 for arm in ('A','B'):
  f=fit['arms'][arm];cc=f['contact'];absolute[arm]={'perLock':{n:{'heldIoU':bool(held[n][arm]['IoU'] is not None and held[n][arm]['IoU']>=.9),'trueP95Arc':held[n][arm]['meanDirectionalP95Mm']<=.05*held[n]['observedArcLengthMm']}for n in names},'newCategoryVsNativeSource':sorted(set(cc['categories'])-set(sr['categories'])),'noNewCategoryVsSource':not(set(cc['categories'])-set(sr['categories'])),'offrootStrictZero':cc['offroot']==0,'geometryExport':f['export']['standardSelectedP_I_UVReadback']}
 # Actual scene boards using equal global cameras. Visible part colors show per-label retained vs generated context explicitly.
 color=part_colours(len(allnames)+1);color[0]=[250,250,250]
 for lab in range(1,len(color)):
  if lab not in sid:color[lab]=[172,174,177]if lab<=26 else[214,211,204]
 clayrows=[];wirerows=[];idrows=[];rootrows=[]
 for y,e in [(0,0),(90,0),(37.5,0),(112.5,0),(157.5,0)]:
  c=camera(obs['globalCameras'][0],y,e);lab=f'{y:+g}°/{e:+g}°';cl={};wi={};ic={}
  for arm,(p,t,l)in scene.items():
   h,d=image(p,t,c);img=clay(p,t,h,c);wire=visible_edges(c(p),t,d,c.span*.0006);x=img.copy();x[wire]=[64,74,84];cl[arm]=img;wi[arm]=x
  g,m=global_eval(c)
  for arm,v in m['visibleMaps'].items():ic[arm]=color[v]
  clayrows.append((lab,cl));wirerows.append((lab,wi));idrows.append((lab,ic))
  if y in (0,37.5):
   # Actual equal crop around observed crown root group, fixed framing and true source scene.
   x=np.array([obs['sourceAssistedRootAnchors'][n]['observedRoot'] for n in names[:7]]).mean(0);xy=c(x[None])[0,:2];cx,cy=np.rint(xy).astype(int);pad=45
   rootrows.append((lab,{arm:np.asarray(Image.fromarray(x).crop((cx-pad,cy-pad,cx+pad,cy+pad)).resize((330,330)))for arm,x in wi.items()}))
 board(clayrows,D/'actual-composed-clay.jpg','Actual assembled native reference | independent and joint brush pieces','Same 14 generated locks, 12 unchanged native pieces. Not a complete regenerated groom.')
 board(wirerows,D/'actual-composed-wire.jpg','Actual world geometry / wire | native, A, B','Unchanged context plus independently editable 256T generated locks; identical framing.')
 board(idrows,D/'actual-visible-layer-IDs.jpg','Actual frontmost semantic layer IDs | native, A, B','Color: each of 14 selected locks; grey: original retained hair; light: other source context.')
 board(rootrows,D/'actual-root-witness.jpg','Actual crown root/near-root geometry | native, A, B','Same crop at inferred common root; only existing native observations and actual candidate meshes.')
 result={'elapsedHeldEvaluationSeconds':time.monotonic()-st,'candidateFreezeSHA':sha(D/'candidate-freeze.json'),'actualSourceNativeSHA':sha(D/'private-truth/source-native.npz'),'knownSourceContactSHA':sha(D/'native-contact-receipt.json'),'heldCameras':cams,'views':views,'globalMean':global_mean,'perLockHeld':held,'comparativePerLockGates':perG,'comparativeGates':G,'comparativePass':all(G.values()),'absoluteGates':absolute,'rootBandGapDiagnostic':root,'actualFrozenRootAnchorsMeanMm':{'A':float(ar[anchor].mean()),'B':float(br[anchor].mean())},'newCategoryVsA':sorted(set(b['categories'])-set(a['categories'])),'boards':{p.name:sha(p)for p in D.glob('actual-*.jpg')},'scope':'Partial replacement actual composed scene 14 generated and 12 retained native labels, known source silhouette/ID oracle observations and fixed true host; no complete reconstructed groom or motion claim.'}
 savej(D/'evaluation-receipt.json',result)
 print('actual held overall',global_mean,G,'root',result['actualFrozenRootAnchorsMeanMm'],'time',result['elapsedHeldEvaluationSeconds'],flush=True)
if __name__=='__main__':main()
