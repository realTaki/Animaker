"""One prospective native cap/body-side local neck ruled Hermite interface; no held fitting."""
from pathlib import Path
import sys,json,time,struct,copy,hashlib,io
import numpy as np
from PIL import Image
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();T=time.monotonic();src=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));m=PosedGLB(src);pf=json.loads((D/'topology-preflight.json').read_text());z=np.load(D/'topology-preflight-private.npz');assert sha(src)==pf['originalNativeSHA256']and sha(D/'topology-preflight-private.npz')==pf['privateSHA256'];roster={n:(a,j,p)for a,j,n,p in m.surfaces()};H=roster['head/0'][2];B=roster['skin.shared-body-field/0'][2];ha={k:m.array(v)for k,v in H['attributes'].items()};ba={k:m.array(v)for k,v in B['attributes'].items()};hp=ha['POSITION'];bp=ba['POSITION'];hf=m.array(H['indices']).reshape(-1,3);bf=m.array(B['indices']).reshape(-1,3);hkeep=z['keep'];bc=z['bodyCap'];Hf=hf[hkeep];Bf=np.delete(bf,bc,axis=0)
O=z['polarOriginXZ']
# Preserve directed native topology, use common true polar angles (both qualified monotonic), no arbitrary arc length registration.
def phase(P,ids):
 ids=np.array(ids,int);q=P[ids][:,[0,2]]-O;s=np.mod(np.arctan2(q[:,0],q[:,1])+np.pi,2*np.pi)/(2*np.pi);k=np.argmin(s);ids=np.roll(ids,-k);s=np.roll(s,-k);assert np.all(np.diff(s)>0);return ids,s
bi,bu=phase(bp,z['bodyRing'][::-1]);hi,hu=phase(hp,z['headRawRing']);low=bp[bi].copy();up=hp[hi].copy();assert len(bi)==16 and len(hi)==72 and up[:,1].min()-low[:,1].max()>.011
def geoNormals(P,F):
 q=P[F];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);out=np.zeros_like(P)
 for j in range(3):np.add.at(out,F[:,j],N)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-30)
physicalH=z['P'];physicalF=z['F'][hkeep];ii=z['ii'];hn=geoNormals(physicalH,physicalF)[ii[hi]];bn=geoNormals(bp,Bf)[bi]
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-30)
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
# Exact ray/edge intersection on native XZ polygon: interpolate other native per-edge quantities by actual ray segment lambda.
def rays(P,u,s,V=None):
 ss=np.where(s<u[0],s+1,s);U=np.r_[u,u[0]+1];ind=np.searchsorted(U,ss,side='right')-1;ind=np.clip(ind,0,len(u)-1);k=(ind+1)%len(u);a=P[ind][:,[0,2]]-O;b=P[k][:,[0,2]]-O;theta=2*np.pi*s-np.pi;d=np.stack([np.sin(theta),np.cos(theta)],1);l=-cross2(a,d)/cross2(b-a,d);assert np.min(l)>-1e-8 and np.max(l)<1+1e-8
 Q=P[ind]+l[:,None]*(P[k]-P[ind]);radius=((Q[:,[0,2]]-O)*d).sum(1);assert radius.min()>.015 and np.max(abs(cross2(Q[:,[0,2]]-O,d)))<1e-8
 return Q,radius,d,None if V is None else V[ind]+l[:,None]*(V[k]-V[ind])
# Middle 32 exact angular stations: body native angles plus each angular midpoint; t=.60 leaves 6.95mm below,4.64 above.
mu=np.sort(np.r_[bu,np.mod((bu+np.r_[bu[1:],bu[0]+1])/2,1.)]);assert len(mu)==32 and np.min(np.diff(mu))>0
t=.60;L,r0,d,NL=rays(low,bu,mu,bn);U,r1,du,NH=rays(up,hu,mu,hn);assert np.array_equal(d,du)
NL=unit(NL);NH=unit(NH);den0=(NL[:,[0,2]]*d).sum(1);den1=(NH[:,[0,2]]*d).sum(1);assert min(den0.min(),den1.min())>.45
dr0=-NL[:,1]/den0;dr1=-NH[:,1]/den1;assert max(abs(dr0).max(),abs(dr1).max())<.8
dy=U[:,1]-L[:,1];y=L[:,1]+t*dy
# Smooth radial profile constrained by true old endpoint tangents; value remains within input radius envelope plus endpoint derivative excursion.
h00=2*t**3-3*t**2+1;h10=t**3-2*t**2+t;h01=-2*t**3+3*t**2;h11=t**3-t**2
r=h00*r0+h10*dy*dr0+h01*r1+h11*dy*dr1;assert r.min()>.015
mid=np.empty((len(mu),3));mid[:,[0,2]]=O+r[:,None]*d;mid[:,1]=y
off=mid-(L*(1-t)+U*t);p=np.r_[low,mid,up];nb,nm,nu=len(low),len(mid),len(up)
def zipstrip(ua,ub,oa,ob):
 na,nn=len(ua),len(ub);i=j=0;ff=[]
 while i<na or j<nn:
  ta=ua[0]+1 if i==na-1 else ua[i+1] if i<na-1 else 10.;tb=ub[0]+1 if j==nn-1 else ub[j+1] if j<nn-1 else 10.
  if ta<=tb:ff.append([oa+i%na,oa+(i+1)%na,ob+j%nn]);i+=1
  else:ff.append([oa+i%na,ob+(j+1)%nn,ob+j%nn]);j+=1
 assert i==na and j==nn
 return ff
F=np.asarray(zipstrip(bu,mu,0,nb)+zipstrip(mu,hu,nb,nb+nm),int);assert len(F)==nb+nm+nm+nu==152
def directed(f,a,b):return bool(np.any((f==a)&(np.roll(f,-1,axis=1)==b)))
def hostHead(a,b):return directed(physicalF,int(ii[a]),int(ii[b]))
assert all(directed(Bf,int(bi[i]),int(bi[(i+1)%nb]))!=directed(F,i,(i+1)%nb)for i in range(nb));assert all(hostHead(hi[i],hi[(i+1)%nu])!=directed(F,nb+nm+i,nb+nm+(i+1)%nu)for i in range(nu))
tri=p[F];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1);assert area.min()>1e-12
rad=tri.mean(1)[:,[0,2]]-O;rad=unit(rad);dot=(unit(cross)[:,[0,2]]*rad).sum(1);assert dot.min()>0,('actual nonoutward bridge',float(dot.min()))
Ngeo=geoNormals(p,F);N=np.r_[ba['NORMAL'][bi],Ngeo[nb:nb+nm],ha['NORMAL'][hi]]
jn=m.doc['skins'][0]['joints'];K=len(jn)
def effective(J,W):
 a=np.zeros((len(J),K))
 for j in range(4):np.add.at(a,(np.arange(len(J)),J[:,j].astype(int)),W[:,j])
 return a
bl=effective(ba['JOINTS_0'][bi],ba['WEIGHTS_0'][bi]);hl=effective(ha['JOINTS_0'][hi],ha['WEIGHTS_0'][hi]);wm=(1-t)*rays(low,bu,mu,bl)[3]+t*rays(up,hu,mu,hl)[3];Jm=np.argsort(-wm,axis=1,kind='stable')[:,:4];Wm=np.take_along_axis(wm,Jm,axis=1);Wm/=Wm.sum(1,keepdims=True)
J=np.r_[ba['JOINTS_0'][bi],Jm,ha['JOINTS_0'][hi]];W=np.r_[ba['WEIGHTS_0'][bi],Wm,ha['WEIGHTS_0'][hi]];assert np.array_equal(J[:nb],ba['JOINTS_0'][bi])and np.array_equal(W[:nb],ba['WEIGHTS_0'][bi])and np.array_equal(J[-nu:],ha['JOINTS_0'][hi])and np.array_equal(W[-nu:],ha['WEIGHTS_0'][hi]);assert np.max(abs(W.sum(1)-1))<1e-6
# Existing actual role head UV/texture and original body color; linear vertex colors on new bridge match exact native source endpoints.
headMat=m.doc['materials'][H['material']];bodyMat=m.doc['materials'][B['material']];tax=headMat['pbrMetallicRoughness']['baseColorTexture']['index'];imageIdx=m.doc['textures'][tax]['source'];im=m.doc['images'][imageIdx];view=m.doc['bufferViews'][im['bufferView']];raw=m.file.bin[view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']];rgb=np.array(Image.open(io.BytesIO(raw)).convert('RGB'),float)/255;rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);height,width=rgb.shape[:2]
def sample(uv):
 xy=uv*np.array([width,height])-.5;u0=np.floor(xy).astype(int);fr=xy-u0;a=rgb[u0[:,1]%height,u0[:,0]%width];b=rgb[u0[:,1]%height,(u0[:,0]+1)%width];c=rgb[(u0[:,1]+1)%height,u0[:,0]%width];d=rgb[(u0[:,1]+1)%height,(u0[:,0]+1)%width];return ((1-fr[:,1,None])*((1-fr[:,0,None])*a+fr[:,0,None]*b)+fr[:,1,None]*((1-fr[:,0,None])*c+fr[:,0,None]*d))
HC=sample(ha['TEXCOORD_0'][hi]);BC=np.tile(np.array(bodyMat['pbrMetallicRoughness']['baseColorFactor'][:3]),(nb,1));MC=(1-t)*rays(low,bu,mu,BC)[3]+t*rays(up,hu,mu,HC)[3];color=np.r_[BC,MC,HC];uv=np.c_[np.r_[bu,mu,hu],np.r_[np.zeros(nb),np.full(nm,t),np.ones(nu)]]
# Append only head index / skin body cap I and native bridge buffers; all other original P/I/UV/J/W, scene resources and animation remain exact.
doc=copy.deepcopy(m.doc);buf=bytearray(m.file.bin)
def add(P,typ,ct=5126,bounds=False,target=34962):
 a=np.ascontiguousarray(P,dtype={5126:'<f4',5123:'<u2',5125:'<u4'}[ct]);buf.extend(b'\0'*(-len(buf)%4));off=len(buf);raw=a.tobytes();buf.extend(raw);ix=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw),target=target));dd=dict(bufferView=ix,componentType=ct,count=a.shape[0],type=typ)
 if bounds:dd['min']=a.reshape(len(a),-1).min(0).tolist();dd['max']=a.reshape(len(a),-1).max(0).tolist()
 out=len(doc['accessors']);doc['accessors'].append(dd);return out
for name,I0 in [('head/0',Hf),('skin.shared-body-field/0',Bf)]:
 node,j,pr=roster[name];dst=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][j];dst['indices']=add(I0.reshape(-1),'SCALAR',5125,target=34963)
mat=len(doc['materials']);doc['materials'].append(dict(name='neck.bridge.original-role-color',doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],metallicFactor=0.,roughnessFactor=.975)))
attrs=dict(POSITION=add(p,'VEC3',bounds=True),NORMAL=add(N,'VEC3'),TEXCOORD_0=add(uv,'VEC2'),COLOR_0=add(color,'VEC3'),JOINTS_0=add(J,'VEC4',5123),WEIGHTS_0=add(W,'VEC4'));index=add(F.reshape(-1),'SCALAR',5125,target=34963);mesh=len(doc['meshes']);doc['meshes'].append(dict(name='neck.local-bridge.old-carrier',primitives=[dict(attributes=attrs,indices=index,material=mat)],extras={'semanticInterface':'original-old-MANJU-cap-rim72-to-body16','headRingNativeRawIDs':hi.tolist(),'bodyRingNativeRawIDs':bi.tolist(),'middlePolarStations':mu.tolist()}));node=len(doc['nodes']);doc['nodes'].append(dict(name='neck.local-bridge.old-carrier',mesh=mesh,skin=0));doc['scenes'][doc.get('scene',0)]['nodes'].append(node);buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);out=D/'candidate-neck-bridge.glb';out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(js)+len(buf)+28,len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
N0=PosedGLB(out);allP=N0.parts();actualT=sum(len(x.triangles)for x in allP);assert actualT==51630-len(z['remove'])-len(bc)+len(F);assert N0.doc['animations']==m.doc['animations']and N0.doc['skins']==m.doc['skins']and N0.file.bin[:len(m.file.bin)]==m.file.bin
receipt={'sourceOldSHA256':sha(src),'candidateSHA256':sha(out),'priorTopologyPreflightSHA256':sha(D/'topology-preflight.json'),'preregSHA256':sha(D/'prereg.sha256'),'actualOldHeadRemovedT':len(z['remove']),'actualOldHeadRetainedT':len(Hf),'actualBodyCapRemovedT':len(bc),'bridgeTriangles':len(F),'bridgeVertices':len(p),'ringCounts':[nb,nm,nu],'nativeTotalTriangles':actualT,'actualWholeParts':len(allP),'bodyCycleRawIDs':bi.tolist(),'headCycleRawIDs':hi.tolist(),'normalizedBodyPolar':bu.tolist(),'normalizedMiddlePolar':mu.tolist(),'normalizedHeadPolar':hu.tolist(),'upperAndLowerNativeRestPositionWeightExact':True,'actualOppositeNativeBodyAndHeadHalfedgesExact':True,'actualSourceHeadTextureSHA256':hashlib.sha256(raw).hexdigest(),'actualSourceHeadTextureSize':[width,height],'actualBridgeUpperLinearColorBounds':[HC.min(0).tolist(),HC.max(0).tolist()],'actualBridgeBodyLinearColor':BC[0].tolist(),'actualHermiteMaxOffsetMm':float(np.max(np.linalg.norm(off,axis=1))*1000),'actualMinGeometricRadialNormalDot':float(dot.min()),'actualHermiteLongitudinalFraction':t,'actualEndpointRadialDerivativeLowMinMax':[float(dr0.min()),float(dr0.max())],'actualEndpointRadialDerivativeHighMinMax':[float(dr1.min()),float(dr1.max())],'actualBridgeMinDoubleAreaM2':float(area.min()),'nativeOriginalBINPrefixExact':True,'nativeOriginalSkinAndClipExact':True,'elapsedSeconds':time.monotonic()-T};(D/'candidate-freeze.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items()if k not in('normalizedBodyPolar','normalizedMiddlePolar','normalizedHeadPolar','bodyCycleRawIDs','headCycleRawIDs')},indent=2))
