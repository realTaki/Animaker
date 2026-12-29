"""One actual frozen adaptive discretization of unchanged long neck profile plus obsolete cap-normal rebind."""
from profile_base import *
import time,struct,copy,io
from PIL import Image
T=time.monotonic();S=json.loads((D/'sampling-prefit.json').read_text());ts=np.asarray(S['sampledT']);u=[np.asarray(x)for x in S['ringAngleStations']];nr=list(map(len,u));assert np.array_equal(u[0],bu)and np.array_equal(u[-1],hu)and nr[0]==16 and nr[-1]==72
offset=np.r_[0,np.cumsum(nr)];q=[profile(a,t)[0]for a,t in zip(u,ts)];q[0]=low.copy();q[-1]=up.copy()
p=np.concatenate(q).astype('<f4');nb,nupper=nr[0],nr[-1];nhi=int(offset[-2])
def zipstrip(ua,ub,oa,ob):
 na,nn=len(ua),len(ub);i=j=0;ff=[]
 while i<na or j<nn:
  ta=ua[0]+1 if i==na-1 else ua[i+1] if i<na-1 else 10.;tb=ub[0]+1 if j==nn-1 else ub[j+1] if j<nn-1 else 10.
  if ta<=tb:ff.append([oa+i%na,oa+(i+1)%na,ob+j%nn]);i+=1
  else:ff.append([oa+i%na,ob+(j+1)%nn,ob+j%nn]);j+=1
 assert i==na and j==nn
 return ff
F=np.asarray([t for i in range(len(ts)-1)for t in zipstrip(u[i],u[i+1],offset[i],offset[i+1])],int);assert len(F)==S['candidateT']==1442
def directed(f,a,b):return bool(np.any((f==a)&(np.roll(f,-1,axis=1)==b)))
def hostHead(a,b):return directed(physicalF,int(ii[a]),int(ii[b]))
assert all(directed(Bf,int(bi[i]),int(bi[(i+1)%nb]))!=directed(F,i,(i+1)%nb)for i in range(nb));assert all(hostHead(hi[i],hi[(i+1)%nupper])!=directed(F,nhi+i,nhi+(i+1)%nupper)for i in range(nupper))
tri=p[F].astype(float);cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1);assert area.min()>1e-12
rad=unit(tri.mean(1)[:,[0,2]]-O);dot=(unit(cross)[:,[0,2]]*rad).sum(1);assert dot.min()>0,('actual nonoutward bridge',float(dot.min()));qual=2*np.sqrt(3)*area/np.sum((np.roll(tri,-1,axis=1)-tri)**2,axis=(1,2))
# Real head sidewall+bridge jointly reconstructed area-weighted actual incident physical geometric normals on the former cap rim.
# Native old cap vertices no longer have the cap; only active retained raw duplicates whose exact physical coordinate is on that rim can change N.
def areaNormals(P,F):
 P=P.astype(float);q=P[F];C=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.zeros_like(P)
 for j in range(3):np.add.at(a,F[:,j],C)
 return a
sideN=areaNormals(physicalH,physicalF);bridgeA=areaNormals(p,F);bridgeN=unit(bridgeA);ring=ii[hi];assert set(ring)==set(z['headRing']);jointN=unit(sideN[ring]+bridgeA[nhi:]);assert np.all(np.linalg.norm(jointN,axis=1)>.99)
oldN=ha['NORMAL'];newN=oldN.copy();usedHead=np.unique(Hf);active=np.intersect1d(usedHead,np.flatnonzero(np.isin(ii,ring)));assert len(active)>=72 and set(ii[active])==set(ring)
mappings={int(k):v for k,v in zip(ring,jointN)}
for row in active:newN[row]=mappings[int(ii[row])]
changed=np.flatnonzero(np.any(oldN!=newN,axis=1));assert set(changed)<=set(active);assert np.array_equal(newN[hi],jointN.astype(oldN.dtype))
N=bridgeN.astype('<f4');N[:nb]=ba['NORMAL'][bi];N[nhi:]=newN[hi]
# Interpolate real native weights with same longitudinal law, body rim preserved exact.
K=len(M.doc['skins'][0]['joints'])
def effective(J,W):
 a=np.zeros((len(J),K))
 for j in range(4):np.add.at(a,(np.arange(len(J)),J[:,j].astype(int)),W[:,j])
 return a
bl=effective(ba['JOINTS_0'][bi],ba['WEIGHTS_0'][bi]);hl=effective(ha['JOINTS_0'][hi],ha['WEIGHTS_0'][hi]);J=[ba['JOINTS_0'][bi]];W=[ba['WEIGHTS_0'][bi]]
for a,t in zip(u[1:-1],ts[1:-1]):
 w=(1-t)*rays(low,bu,a,bl)[3]+t*rays(up,hu,a,hl)[3];j=np.argsort(-w,axis=1,kind='stable')[:,:4];ww=np.take_along_axis(w,j,axis=1);ww/=ww.sum(1,keepdims=True);J.append(j);W.append(ww)
J=np.concatenate(J+[ha['JOINTS_0'][hi]]);W=np.concatenate(W+[ha['WEIGHTS_0'][hi]]);assert np.array_equal(J[:nb],ba['JOINTS_0'][bi])and np.array_equal(W[:nb],ba['WEIGHTS_0'][bi])and np.array_equal(J[nhi:],ha['JOINTS_0'][hi])and np.array_equal(W[nhi:],ha['WEIGHTS_0'][hi]);assert np.max(abs(W.sum(1)-1))<1e-6
headMat=M.doc['materials'][H['material']];bodyMat=M.doc['materials'][B['material']];tax=headMat['pbrMetallicRoughness']['baseColorTexture']['index'];imageIdx=M.doc['textures'][tax]['source'];im=M.doc['images'][imageIdx];view=M.doc['bufferViews'][im['bufferView']];raw=M.file.bin[view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']];rgb=np.array(Image.open(io.BytesIO(raw)).convert('RGB'),float)/255;rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);height,width=rgb.shape[:2]
def sample(uv):
 xy=uv*np.array([width,height])-.5;u0=np.floor(xy).astype(int);fr=xy-u0;a=rgb[u0[:,1]%height,u0[:,0]%width];b=rgb[u0[:,1]%height,(u0[:,0]+1)%width];c=rgb[(u0[:,1]+1)%height,u0[:,0]%width];d=rgb[(u0[:,1]+1)%height,(u0[:,0]+1)%width];return ((1-fr[:,1,None])*((1-fr[:,0,None])*a+fr[:,0,None]*b)+fr[:,1,None]*((1-fr[:,0,None])*c+fr[:,0,None]*d))
HC=sample(ha['TEXCOORD_0'][hi]);BC=np.tile(np.array(bodyMat['pbrMetallicRoughness']['baseColorFactor'][:3]),(nb,1));color=np.concatenate([BC]+[(1-t)*rays(low,bu,a,BC)[3]+t*rays(up,hu,a,HC)[3]for a,t in zip(u[1:-1],ts[1:-1])]+[HC]);uv=np.concatenate([np.c_[a,np.full(len(a),t)]for a,t in zip(u,ts)])
doc=copy.deepcopy(M.doc);buf=bytearray(M.file.bin)
def add(P,typ,ct=5126,bounds=False,target=34962):
 a=np.ascontiguousarray(P,dtype={5126:'<f4',5123:'<u2',5125:'<u4'}[ct]);buf.extend(b'\0'*(-len(buf)%4));of=len(buf);raw=a.tobytes();buf.extend(raw);ix=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=of,byteLength=len(raw),target=target));dd=dict(bufferView=ix,componentType=ct,count=a.shape[0],type=typ)
 if bounds:dd['min']=a.reshape(len(a),-1).min(0).tolist();dd['max']=a.reshape(len(a),-1).max(0).tolist()
 out=len(doc['accessors']);doc['accessors'].append(dd);return out
for name,I0 in [('head/0',Hf),('skin.shared-body-field/0',Bf)]:
 node,j,pr=roster[name];dst=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][j];dst['indices']=add(I0.reshape(-1),'SCALAR',5125,target=34963)
 if name=='head/0':dst['attributes']['NORMAL']=add(newN,'VEC3')
mat=len(doc['materials']);doc['materials'].append(dict(name='neck.bridge.original-role-color',doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],metallicFactor=0.,roughnessFactor=.975)))
attrs=dict(POSITION=add(p,'VEC3',bounds=True),NORMAL=add(N,'VEC3'),TEXCOORD_0=add(uv,'VEC2'),COLOR_0=add(color,'VEC3'),JOINTS_0=add(J,'VEC4',5123),WEIGHTS_0=add(W,'VEC4'));index=add(F.reshape(-1),'SCALAR',5125,target=34963);mesh=len(doc['meshes']);doc['meshes'].append(dict(name='neck.local-bridge.old-carrier',primitives=[dict(attributes=attrs,indices=index,material=mat)],extras={'semanticInterface':'native-cap-rim72-deeper-body16-wider-source-qualified-Hermite','headRingNativeRawIDs':hi.tolist(),'bodyRingNativeRawIDs':bi.tolist(),'sampledLongitudinalT':ts.tolist(),'angleStations':[x.tolist()for x in u]}));node=len(doc['nodes']);doc['nodes'].append(dict(name='neck.local-bridge.old-carrier',mesh=mesh,skin=0));doc['scenes'][doc.get('scene',0)]['nodes'].append(node);buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);out=D/'candidate-neck-bridge.glb';out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(js)+len(buf)+28,len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
N0=PosedGLB(out);allP=N0.parts();actualT=sum(len(x.triangles)for x in allP);assert actualT==S['plannedWholeT']==52876;assert N0.doc['animations']==M.doc['animations']and N0.doc['skins']==M.doc['skins']and N0.file.bin[:len(M.file.bin)]==M.file.bin
rec={'sourceOldSHA256':sha(SRC),'previousLongNativeSHA256':sha(L/'candidate-neck-bridge.glb'),'candidateSHA256':sha(out),'priorTopologyPreflightSHA256':sha(D/'preflight.json'),'previousAdaptiveNativeSHA256':sha(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}/candidate-neck-bridge.glb'))),'adaptiveSamplingPrefitSHA256':sha(D/'sampling-prefit.json'),'preregSHA256':sha(D/'prereg.sha256'),'actualOldHeadRemovedT':len(z['remove']),'actualOldHeadRetainedT':len(Hf),'actualBodyCapRemovedT':len(bc),'bridgeTriangles':len(F),'bridgeVertices':len(p),'ringCounts':nr,'ringOffsets':offset.tolist(),'nativeTotalTriangles':actualT,'actualWholeParts':len(allP),'bodyCycleRawIDs':bi.tolist(),'headCycleRawIDs':hi.tolist(),'upperAndLowerNativeRestPositionWeightExact':True,'actualOppositeNativeBodyAndHeadHalfedgesExact':True,'actualSourceHeadTextureSHA256':hashlib.sha256(raw).hexdigest(),'actualSourceHeadTextureSize':[width,height],'actualMinGeometricRadialNormalDot':float(dot.min()),'actualBridgeMinDoubleAreaM2':float(area.min()),'actualBridgeTriangleQualityMinP05Median':np.percentile(qual,[0,5,50]).tolist(),'actualKnownCapNativeRowsReboundCount':len(changed),'changedHeadNormalRawIDs':changed.tolist(),'actualOriginalHeadNormalReboundActivePhysical72':True,'nativeOriginalBINPrefixExact':True,'nativeOriginalSkinAndClipExact':True,'elapsedSeconds':time.monotonic()-T};(D/'candidate-freeze.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k not in('bodyCycleRawIDs','headCycleRawIDs','changedHeadNormalRawIDs')},indent=2))
