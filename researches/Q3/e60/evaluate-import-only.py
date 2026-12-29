"""Post-freeze actual native evaluator. Only true original target P/I, native root/host and fixed held cameras."""
from source import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time,resource,struct,subprocess
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.sparse.csgraph import connected_components
from PIL import ImageDraw,ImageFont
from fit import data,F as Fexpect
FORMS=('source','A','B','Bcap')
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def topo(P,F,cap=False):
 E,ix,iv,c=np.unique(np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_index=True,return_inverse=True,return_counts=True);raw=F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
 sd=sum(int(np.array_equal(q[0],q[1]))for k in np.flatnonzero(c==2)for q in [raw[iv==k]])
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)/2
 adj=coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(P),len(P))).tocsr();comp=connected_components(adj,directed=False)[0]
 bd=E[c==1];deg=np.bincount(bd.ravel(),minlength=len(P));bcyc=bool(len(bd)==7 and len(np.flatnonzero(deg))==7 and np.all(deg[deg>0]==2));own=exact(P,F,np.ones(len(F),bool))
 return {'V':len(P),'T':len(F),'components':int(comp),'Euler':int(len(P)-len(E)+len(F)),'boundaryEdges':len(bd),'boundaryVertices':np.unique(bd).astype(int).tolist(),'validBoundary':bool(len(bd)==0 if cap else bcyc),'sameDirected':sd,'nonmanifold':int((c>2).sum()),'degenerate':int((area<=1e-12).sum()),'minAreaMM2':float(area.min()*1e6),'selfPairs':own.tolist(),'isolatedStrictSelf':len(own)}
def sections(P,F,L,C,y):
 q=(P-C)@L.T*1000;T=q[F];out=[]
 for t in T:
  pts=[]
  for i,j in ((0,1),(1,2),(2,0)):
   a,b=t[i],t[j];d=b[1]-a[1]
   if abs(d)>1e-12 and min(a[1],b[1])-1e-9<=y<=max(a[1],b[1])+1e-9:
    x=a+(b-a)*((y-a[1])/d)
    if not any(np.linalg.norm(x-z)<1e-7 for z in pts):pts.append(x)
  if len(pts)==2 and np.linalg.norm(pts[1]-pts[0])>1e-8:out.append(np.array(pts)[:,[0,2]])
 return np.asarray(out).reshape(-1,2,2)
def seg_dist(P,S):
 a,b=S[:,0],S[:,1];u=b-a;den=(u*u).sum(1);res=[]
 for q in P:
  w=np.clip(((q-a)*u).sum(1)/den,0,1);res.append(np.linalg.norm(q-a-w[:,None]*u,axis=1).min())
 return np.array(res)
def sim_section(A,B):
 if min(len(A),len(B))==0:return None
 t=(np.arange(8)+.5)/8
 pa=(A[:,0,None]+(A[:,1]-A[:,0])[:,None]*t[None,:,None]).reshape(-1,2)
 pb=(B[:,0,None]+(B[:,1]-B[:,0])[:,None]*t[None,:,None]).reshape(-1,2)
 errors=np.r_[seg_dist(pa,B),seg_dist(pb,A)]
 return {'sourceSeg':len(A),'candidateSeg':len(B),'sourceApproxPerimeterMM':float(np.linalg.norm(A[:,1]-A[:,0],axis=1).sum()),'candidateApproxPerimeterMM':float(np.linalg.norm(B[:,1]-B[:,0],axis=1).sum()),'symmetricMeanMM':float(errors.mean()),'symmetricP95MM':float(np.percentile(errors,95)),'maxMM':float(errors.max())}
def surface(P,F,Q,G):
 w=np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6],[.45,.45,.1],[.45,.1,.45],[.1,.45,.45]])
 def sample(P,F):return np.einsum('kab,ia->kib',P[F],w).reshape(-1,3)
 src=sample(P,F);tar=sample(Q,G);a=np.array([near(q,Q[G])[0]*1000 for q in src]);b=np.array([near(q,P[F])[0]*1000 for q in tar]);x=np.r_[a,b]
 return {'sourceSamples':len(a),'candidateSamples':len(b),'sourceToCandidateMeanMM':float(a.mean()),'candidateToSourceMeanMM':float(b.mean()),'symmetricMeanMM':float(x.mean()),'symmetricP95MM':float(np.percentile(x,95)),'symmetricMaxMM':float(x.max())}
def contact(c,P,F,root):
 HP,HF=c['hostP'],c['hostF'];A=cross_exact(P,F,HP,HF);k=(P[F].mean(1)-c['C'])@c['L'][1]*1000
 off=A[k[A[:,0]]>.15*data()['commonTravel']];ids=lambda a:sorted({tuple(c['hostIDs'][int(i)])for i in a[:,1]})
 R=P[root];dist=np.array([near(q,HP[HF])[0]*1000 for q in np.vstack((R,(R+np.roll(R,-1,axis=0))/2,R.mean(0)))])
 return {'pairs':len(A),'offRootPairs':len(off),'strictRawPairs':[[int(i),*c['hostIDs'][int(j)]]for i,j in A],'hostIDs':ids(A),'offRootHostIDs':ids(off),'rootDistanceMM':dist.tolist(),'rootMedian14MM':float(np.median(dist[:14])),'rootMax14MM':float(dist[:14].max()),'rootMin14MM':float(dist[:14].min()),'rootCenterMM':float(dist[-1]),'rootSupportPass':bool(dist[:14].max()<=4 and np.median(dist[:14])<=2 and dist[:14].min()<=.5 and dist[-1]<=7)}
def iou(a,b):
 n=(a|b).sum();return float((a&b).sum()/n)if n else None
def maskerr(a,b):
 aa=a&~binary_erosion(a);bb=b&~binary_erosion(b)
 if not aa.any()or not bb.any():return None
 x=np.r_[distance_transform_edt(~bb)[aa],distance_transform_edt(~aa)[bb]]
 return {'meanPx':float(x.mean()),'p95Px':float(np.percentile(x,95))}
def colored(P,F,hit,cam,n):
 im=clay(P,F,hit,cam);m=(hit>=0)&(hit<n);im[m]=(im[m].astype(float)*[.80,.92,1.10]).clip(0,255).astype(np.uint8);return im
def write_glb(P,I,path,cap=False):
 # True physical index -> UV-split diagnostic draw vertices; same actual triangle-corner P and original physical open ring.
 p=[];uv=[];ii=[];mapid=[];n=np.zeros_like(P,dtype=np.float64)
 tr=P[I].astype(float);fn=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]);np.add.at(n,I.ravel(),np.repeat(fn,3,axis=0));n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 for i in range(10):
  for j in range(8):
   k=i*7+j%7;p.append(P[k]);mapid.append(k);uv.append((j/7,i/10))
 for j in range(7):
  p.append(P[70]);mapid.append(70);uv.append(((j+.5)/7,1.))
 for i in range(9):
  for j in range(7):
   a=i*8+j;b=a+1;c=a+8;d=b+8;ii.extend(((a,b,c),(b,d,c)))
 for j in range(7):ii.append((72+j,73+j,80+j))
 if cap:
  r=P[:7].astype(float);origin=r.mean(0);_,s,V=np.linalg.svd(r-origin,full_matrices=False);lr=(r-origin)@V[:2].T;m=np.max(np.ptp(lr,axis=0));x=lr/m+.5
  for j in range(7):p.append(P[j]);mapid.append(j);uv.append(x[j].tolist())
  for tri in I[133:]:ii.append(tuple(87+int(k)for k in tri))
 a=np.array(p,dtype='<f4');U=np.array(uv,dtype='<f4');Nrm=n[np.array(mapid)].astype('<f4');ind=np.array(ii,dtype='<u2')
 assert np.array_equal(a[ind],P[I])
 buf=bytearray();views=[];acc=[]
 for arr,target,ctype,typ in ((a,34962,5126,'VEC3'),(Nrm,34962,5126,'VEC3'),(U,34962,5126,'VEC2'),(ind.ravel(),34963,5123,'SCALAR')):
  q=arr.tobytes();offset=len(buf);buf.extend(q);buf.extend(b'\0'*(-len(buf)%4));views.append({'buffer':0,'byteOffset':offset,'byteLength':len(q),'target':target});r={'bufferView':len(views)-1,'componentType':ctype,'count':len(arr),'type':typ}
  if len(acc)==0:r|={'min':arr.min(0).tolist(),'max':arr.max(0).tolist()}
  acc.append(r)
 j={'asset':{'version':'2.0','generator':'Animake actual source-known open accent diagnostic'},'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':acc,'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.55,.73,.9,1],'metallicFactor':0,'roughnessFactor':1}}],'meshes':[{'name':'Accent','primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0}]}],'nodes':[{'mesh':0,'name':'Accent'}],'scenes':[{'nodes':[0]}],'scene':0}
 js=json.dumps(j,separators=(',',':')).encode();js+=b' '*(-len(js)%4);path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+buf)
 # Reparse ordinary standard GLB without in-memory buffers.
 raw=path.read_bytes();L,typ=struct.unpack_from('<II',raw,12);jj=json.loads(raw[20:20+L]);bl,bt=struct.unpack_from('<II',raw,20+L);bb=raw[28+L:];assert bt==0x004e4942 and bl==len(bb)
 def read(i):
  t=jj['accessors'][i];v=jj['bufferViews'][t['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2'}[t['componentType']]);n={'VEC3':3,'VEC2':2,'SCALAR':1}[t['type']];return np.frombuffer(bb,dt,count=t['count']*n,offset=v['byteOffset']).reshape(-1,n)
 P2=read(0);I2=read(3).reshape(-1,3);uv2=read(2);n2=read(1)
 return {'SHA':hf(path),'rawV':len(P2),'physicalV':len(np.unique(P2,axis=0)),'T':len(I2),'actualCornerPExact':bool(np.array_equal(P2[I2],P[I])),'UVExact':bool(np.array_equal(uv2,U)),'normalExact':bool(np.array_equal(n2,Nrm)),'validFiniteUVandNormal':bool(np.isfinite(uv2).all()and np.isfinite(n2).all()),'byteLength':len(raw),'skin':False,'scope':'ordinary static diagnostic UV seam-split; no native shader/skin'}
def board(E,rows,imgs):
 # Source/ A / B / cap, all held views, real native selected owner highlighted. Use compact selected actual rows only.
 f=ImageFont.truetype(FONT,19);fs=ImageFont.truetype(FONT,14)
 keys=[('root',30,20),('root',135,-20),('global',22,15),('global',78,-18),('global',-68,16),('global',158,-15)]
 W=288;H=288;B=Image.new('RGB',(4*W,45+len(keys)*(H+26)),(245,245,245));dr=ImageDraw.Draw(B)
 for j,k in enumerate(FORMS):dr.text((j*W+10,9),('Native source' if k=='source' else 'A movable root' if k=='A' else 'B fixed open root' if k=='B' else 'B + root cap only'),font=f,fill=(20,20,20))
 for i,k in enumerate(keys):
  y=45+i*(H+26);dr.text((7,y),f'{k[0]} yaw{k[1]} elev{k[2]} -- actual assembled winning owner',font=fs,fill=(20,20,20))
  for j,a in enumerate(FORMS):
   q=imgs[(k,a,'assembled')];B.paste(Image.fromarray(q).resize((W,H),Image.Resampling.LANCZOS),(j*W,y+22))
 B.save(E/'actual-held-assembled.jpg',quality=94)
 B=Image.new('RGB',(4*W,45+3*(H+26)),(248,248,248));dr=ImageDraw.Draw(B)
 for j,a in enumerate(FORMS):dr.text((j*W+10,9),('Native source'if a=='source'else a),font=f,fill=(20,20,20))
 for i,k in enumerate(keys[:3]):
  y=45+i*(H+26);dr.text((7,y),f'{k[0]} yaw{k[1]} elev{k[2]} -- actual isolated clay',font=fs,fill=(20,20,20))
  for j,a in enumerate(FORMS):B.paste(Image.fromarray(imgs[(k,a,'isolated')]).resize((W,H),Image.Resampling.LANCZOS),(j*W,y+22))
 B.save(E/'actual-held-isolated.jpg',quality=94)
def root_board(E,c,shapes):
 # actual root-local orthographic side with original host+wire, no source or target remodeling.
 w=480;im=Image.new('RGB',(4*w,w+38),'white');dr=ImageDraw.Draw(im);font=ImageFont.truetype(FONT,18)
 for i,a in enumerate(FORMS):
  P,F,root=shapes[a];q=dict(c,P=P,I=F);cam=Camera(c['C'],.05,size=(w,w));cam.axes=c['L'].copy();h,_,pp,ff=assembled(q,cam)
  pix=colored(pp,ff,h,cam,len(F));tmp=Image.fromarray(pix);d=ImageDraw.Draw(tmp);pr=cam(P);edges=np.unique(np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
  for u,v in edges:
   if min(pr[u,1],pr[v,1])<w and max(pr[u,1],pr[v,1])>=0:d.line(tuple(pr[[u,v],:2].ravel()),fill=(30,60,100),width=1)
  for j,k in enumerate(root):
   x,y=pr[k,:2];d.ellipse((x-3,y-3,x+3,y+3),fill='orange');n=root[(j+1)%len(root)];d.line((x,y,*pr[n,:2]),fill='orange',width=2)
  im.paste(tmp,(i*w,38));dr.text((i*w+10,8),('Native source'if a=='source'else a)+' actual root / wire overlay',font=font,fill='black')
 im.save(E/'actual-root-wire.jpg',quality=95)
def main():
 st=time.monotonic();subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 O=D/'candidate';freeze=json.loads((O/'freeze.json').read_text());assert freeze['preregLock']==hf(D/'protocol.sha256')and hf(O/'fit.json')==freeze['fitReceipt'] and all(hf(O/f'{a}.npz')==v for a,v in freeze['candidateFiles'].items());assert freeze['sourceRootFloat32ExactB']
 sel,_=load();c=extract(sel,1975);qual=json.loads((D/'source-qualification.json').read_text())['sourceCohort']['1975']
 assert ah(c['P'])==qual['sourceP_SHA']and ah(c['I'])==qual['sourceI_SHA']and ah(c['hostP'])==qual['retainedHostP_SHA']and ah(c['hostF'])==qual['retainedHostI_SHA']
 shapes={'source':(c['P'],c['I'],c['root'])}
 E=D/'evaluated';E.mkdir(exist_ok=False);G=O/'diagnostic-glb';G.mkdir(exist_ok=False);s0=data();fit=json.loads((O/'fit.json').read_text())
 for a in ('A','B'):
  z=np.load(O/f'{a}.npz');P=z['P'];F=z['I'];assert np.array_equal(F,Fexpect);shapes[a]=(P,F,np.arange(7))
 P,F,rr=shapes['B'];Fc=np.vstack((F,np.array([[0,j+1,j]for j in range(1,6)],dtype=F.dtype)));shapes['Bcap']=(P,Fc,rr)
 rows={};srcHost=None;phys={}
 for a,(P,F,root)in shapes.items():
  t=topo(P,F,a=='Bcap');z=contact(c,P,F,root)
  phys[a]={'topology':t,'contact':z}
  if a=='source':srcHost={tuple(x)for x in z['hostIDs']};srcOff={tuple(x)for x in z['offRootHostIDs']}
  else:
   z['newHostIDs']=sorted({tuple(x)for x in z['hostIDs']}-srcHost);z['newOffRootHostIDs']=sorted({tuple(x)for x in z['offRootHostIDs']}-srcOff);z['newHostCount']=len(z['newHostIDs']);z['newOffRootHostCount']=len(z['newOffRootHostIDs']);z['rootPMaxChangeMM']=float(np.linalg.norm(P[root]-c['rootP'],axis=1).max()*1000)
   phys[a]['diagnosticGLB']=write_glb(P,F,G/f'{a}.glb',a=='Bcap')
   srctip=c['P'][c['layers']==10][0];sec=[]
   for y in s0['commonTravel']*np.array([.2,.35,.5,.65,.8]):
    v=sim_section(sections(c['P'],c['I'],c['L'],c['C'],y),sections(P,F,c['L'],c['C'],y));sec.append({'yMM':float(y),'stat':v})
   phys[a]|={'actualTipErrorMM':float(np.linalg.norm(P[70]-srctip)*1000),'sectionRows':sec,'meanSectionErrorMM':float(np.mean([v['stat']['symmetricMeanMM']for v in sec]))if all(v['stat']is not None for v in sec)else None,'surfaceError':surface(c['P'],c['I'],P,F)}
  print(a,'topo',t['isolatedStrictSelf'],'contact',z['pairs'],z['offRootPairs'],'root',z['rootMax14MM'],'new',z.get('newHostCount'),flush=True)
 cams=[('root',y,p,root_cam(c,y,p))for y,p in HELD_ROOT]+[('global',y,p,glob_cam(c,y,p))for y,p in HELD_GLOBAL];imgs={};masks={}
 for family,y,p,cam in cams:
  k=(family,y,p);rs={}
  for a,(P,F,root)in shapes.items():
   q=dict(c,P=P,I=F);h,z=isolated(q,cam);iso=h>=0;imgs[(k,a,'isolated')]=clay(P,F,h,cam)
   hh,dd,pp,ff=assembled(q,cam);asm=(hh>=0)&(hh<len(F));imgs[(k,a,'assembled')]=colored(pp,ff,hh,cam,len(F));masks[(k,a)]=(iso,asm)
   rs[a]={'isolatedPixels':int(iso.sum()),'visibleOwnerPixels':int(asm.sum())}
   if a!='source':
    u,v=masks[(k,'source')];rs[a]|={'isolatedIoU':iou(u,iso),'isolatedBoundary':maskerr(u,iso),'assembledOwnerIoU':iou(v,asm),'newVisibleOwnerPixels':int((asm&~v).sum())}
    if a=='Bcap':
     u,v=masks[(k,'B')];rs[a]|={'capOnlyVisiblePixels':int(((hh>=133)&(hh<138)).sum()),'BvsCapIsolatedMaskDeltaPixels':int((u!=iso).sum()),'BvsCapAssembledOwnerDeltaPixels':int((v!=asm).sum())}
  rows[str(k)]={'camera':cam.describe(),'sourceVisibleEligible':rs['source']['visibleOwnerPixels']>=100,'rows':rs}
 vis=[r for r in rows.values()if r['sourceVisibleEligible']];lo=[r for r in rows.values()if not r['sourceVisibleEligible']]
 for a in ('A','B','Bcap'):
  x=phys[a];t=x['topology'];g=x['diagnosticGLB'];z=x['contact']
  x['held']={'meanIsolatedIoU':float(np.mean([r['rows'][a]['isolatedIoU']for r in rows.values()])),'meanAssembledOwnerIoU':float(np.mean([r['rows'][a]['assembledOwnerIoU']for r in vis]))if vis else None,'eligibleVisibleViews':len(vis),'maxNewLowVisiblePixels':max([r['rows'][a]['newVisibleOwnerPixels']for r in lo],default=0)}
  if a=='Bcap':continue
  h=x['held'];x['gates']={'solver':bool(fit['status'][a]['converged']),'topologyGLB':bool(t['Euler']==1 and t['components']==1 and t['validBoundary']and t['boundaryVertices']==list(range(7))and t['sameDirected']==t['nonmanifold']==t['degenerate']==t['isolatedStrictSelf']==0 and g['actualCornerPExact']and g['UVExact']and g['normalExact']and g['validFiniteUVandNormal']and g['physicalV']==71),'trueTip':x['actualTipErrorMM']<=2.5,'sectionSurface':bool(x['meanSectionErrorMM']is not None and x['meanSectionErrorMM']<=1.8 and x['surfaceError']['symmetricP95MM']<=4),'isolatedIoU':h['meanIsolatedIoU']>=.90,'assembledVisibility':bool(h['eligibleVisibleViews']>=2 and h['meanAssembledOwnerIoU']>=.80 and h['maxNewLowVisiblePixels']<=50),'rootSupport':z['rootSupportPass'],'sourceRelativeContact':bool(z['newHostCount']==z['newOffRootHostCount']==0 and z['offRootPairs']<=phys['source']['contact']['offRootPairs'] and t['isolatedStrictSelf']==0)}
  x['strictGatesPassed']=sum(x['gates'].values());x['strictPass']=all(x['gates'].values())
 A,B=phys['A'],phys['B'];a,b=A['contact'],B['contact'];ahh,bhh=A['held'],B['held']
 relative={'rootSupportBenefit':bool(b['rootSupportPass'] and(not a['rootSupportPass']or a['rootMax14MM']-b['rootMax14MM']>=1 or a['rootMedian14MM']-b['rootMedian14MM']>=.5)),'tipNoninferiority':B['actualTipErrorMM']<=A['actualTipErrorMM']+.5,'sectionNoninferiority':bool(A['meanSectionErrorMM'] is not None and B['meanSectionErrorMM']is not None and B['meanSectionErrorMM']<=A['meanSectionErrorMM']+.25),'surfaceNoninferiority':B['surfaceError']['symmetricP95MM']<=A['surfaceError']['symmetricP95MM']+.5,'isolatedNoninferiority':bhh['meanIsolatedIoU']>=ahh['meanIsolatedIoU']-.02,'visibleNoninferiority':bool(bhh['meanAssembledOwnerIoU']is not None and ahh['meanAssembledOwnerIoU']is not None and bhh['meanAssembledOwnerIoU']>=ahh['meanAssembledOwnerIoU']-.03 and bhh['maxNewLowVisiblePixels']<=ahh['maxNewLowVisiblePixels']),'contactNoninferiority':bool(b['newHostCount']<=a['newHostCount']and b['newOffRootHostCount']<=a['newOffRootHostCount']and b['offRootPairs']<=a['offRootPairs']and B['topology']['isolatedStrictSelf']==0)}
 cap=phys['Bcap'];idsB={tuple(x)for x in b['hostIDs']};cap['pureCapComparison']={'sameBPhysicalP':bool(np.array_equal(shapes['Bcap'][0],shapes['B'][0])),'sameExteriorI':bool(np.array_equal(shapes['Bcap'][1][:133],shapes['B'][1])),'additionalTriangles':5,'capFaceOnlyStrictHostPairs':[x for x in cap['contact']['strictRawPairs'] if x[0]>=133],'additionalHostIDsVsB':sorted({tuple(x)for x in cap['contact']['hostIDs']}-idsB),'capActualStrictSelf':cap['topology']['isolatedStrictSelf'],'actualCapVisiblePixelsAllViews':[r['rows']['Bcap']['capOnlyVisiblePixels']for r in rows.values()],'actualCapOwnerDeltaAllViews':[r['rows']['Bcap']['BvsCapAssembledOwnerDeltaPixels']for r in rows.values()]}
 board(E,rows,imgs);root_board(E,c,shapes)
 out={'sourceSHA':hf(SOURCE/'Akane-PC1.1-author.fbx'),'protocolSHA':hf(D/'protocol.sha256'),'candidateFreezeSHA':hf(O/'freeze.json'),'key1975QualifiedOnly':True,'key2011StoppedAtSource':True,'scope':'Known ordered root, one actual native 133T static CC0 accent; geometry only, no native motion or identity/role generalization','trueActualSourceAndArms':phys,'heldActualViews':rows,'relativeFixedRootGates':relative,'relativeGatesPassed':sum(relative.values()),'relativePass':all(relative.values()),'scopedPreference':bool(B['strictPass']and all(relative.values())),'figureSHA':{n:hf(E/n)for n in ('actual-held-assembled.jpg','actual-held-isolated.jpg','actual-root-wire.jpg')},'elapsedS':time.monotonic()-st,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 wr(E/'result.json',out)
 for a in ('A','B'):
  q=phys[a];print(a,q['strictGatesPassed'],'/8',q['gates'],'tip',q['actualTipErrorMM'],'section',q['meanSectionErrorMM'],'surface',q['surfaceError']['symmetricP95MM'],'held',q['held'],flush=True)
 print('relative',relative,'cap',cap['pureCapComparison'],'resultSHA',hf(E/'result.json'),flush=True)
if __name__=='__main__':main()
