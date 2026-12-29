"""Actual native previous Pilot chart transfer into round2 exact independent role.
Input old user-owned authored hair (real geometry & original pigment atlas),
not a fresh image-only rebuild. Fixed broad radial seating from old/new physical
host rays. Same torso-hanging spatial weight field, native body/head/rig exact."""
import runpy,struct,copy
globals().update(runpy.run_path(str(__import__('pathlib').Path(__file__).parent/'prior-hair-charts.py')))
from scipy.ndimage import gaussian_filter,map_coordinates
from PIL import Image
import io
from posed_glb import join
start=time.monotonic()
S=json.loads((D/'stage/prior-hair-selection.json').read_text());assert S['predictedHairT']<=6200
motion=D/'stage/pilot-motion.glb';assert sha(motion)=='2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9'
ng=PosedGLB(motion)
# Genuine source and target scalp radial support, no source-image-per-camera adjustment.
# Actual native head center consistent world coordinates. Only upper hair eligible for radial seating.
mid=np.array([0,1.558,0.002]);phi=np.arange(72)*2*np.pi/72;theta=np.arange(29)*5*np.pi/180
directions=np.array([[np.sin(t)*np.sin(a),np.cos(t),np.sin(t)*np.cos(a)]for t in theta for a in phi])
def ray_support(parts):
 pp,ff,own=join(parts);tri=pp[ff]-mid;A=tri[:,0];E1=tri[:,1]-A;E2=tri[:,2]-A;s0=-A;q=np.cross(s0,E1);num=np.einsum('ij,ij->i',E2,q);r=[]
 for d in directions:
  h=np.cross(d,E2);det=np.einsum('ij,ij->i',E1,h);valid=abs(det)>1e-12;inv=np.divide(1,det,out=np.zeros_like(det),where=valid)
  u=np.einsum('ij,ij->i',s0,h)*inv;v=q@d*inv;t=num*inv
  keep=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>.005)&(t<.23)
  r.append(np.max(t[keep]) if np.any(keep)else np.nan)
 return np.asarray(r).reshape(len(theta),len(phi))
oldHost=[x for x in g.parts()if x.name=='Face/0'];newHost=[x for x in ng.parts()if x.name.startswith(('Head ·','Ear.','Nose ·','Neck ·'))]
assert oldHost and newHost
ro=ray_support(oldHost);rn=ray_support(newHost);valid=np.isfinite(ro)&np.isfinite(rn)
# Sparse polar bins without physical support abstain; normalized Gaussian smooths only valid measure.
dif=np.where(valid,np.clip(rn-ro,-.025,.025),0)
vv=gaussian_filter(valid.astype(float),sigma=(1.0,1.3),mode=('nearest','wrap'))
smoothed=gaussian_filter(dif,sigma=(1.,1.3),mode=('nearest','wrap'))/np.maximum(vv,1e-9)
smoothed=np.where(vv>.50,smoothed,0)
# At true polar crown one averaged value; fade near open neck and below skull, avoid independent per-strand shuffling.
smoothed[0]=smoothed[0].mean();smoothed=np.clip(smoothed,-.025,.025)
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def field(p):
 p=np.asarray(p,float);v=p-mid;rr=np.linalg.norm(v,axis=-1);unit=v/np.maximum(rr[:,None],1e-15)
 th=np.arccos(np.clip(unit[:,1],-1,1));ph=np.mod(np.arctan2(unit[:,0],unit[:,2]),2*np.pi)
 # Pad periodic azimuth before cubic interpolation to keep derivative continuous.
 x=np.clip(th*36/np.pi,0,28);z=ph*72/(2*np.pi)+3
 ext=np.pad(smoothed,((0,0),(3,3)),mode='wrap');delta=map_coordinates(ext,[x,z],order=3,mode='nearest',prefilter=True)
 fade=smooth((p[:,1]-1.45)/.085)*(1-smooth((th-116*np.pi/180)/(24*np.pi/180)))
 # 2.8mm common upper radial allowance for chord error and source/host differences.
 d=fade*(delta+.0028)
 return p+unit*d[:,None]
mapped=field(P)
# Native old authored normals transformed by true broad rest-space Jacobian (not normals copied to hide shape).
eps=2e-5;J=np.stack([(field(P+np.eye(3)[i]*eps)-field(P-np.eye(3)[i]*eps))/(2*eps)for i in range(3)],axis=-1)
det=np.linalg.det(J);assert det.min()>.35,(det.min(),np.quantile(det,[.01,.5,.99]))
norm=np.einsum('vab,vb->va',np.linalg.inv(J).transpose(0,2,1),N);norm/=np.maximum(1e-20,np.linalg.norm(norm,axis=1,keepdims=True))
# Reuse the exact same world-space weight rule as accepted native motion candidate. 
# For exact positions shared across charts (including duplicate UV seams) ensure same row bytes.
base=copy.deepcopy(ng.doc);b0=bytes(ng.file.bin);B=bytearray(b0)
jn={base['nodes'][j]['name']:i for i,j in enumerate(base['skins'][0]['joints'])}
def wireweights(p):
 st=smooth((1.50-p[:,1].astype(float))/.16);ss=smooth((p[:,0].astype(float)+.035)/.07)
 w=np.c_[1-st,.88*st,.12*st*ss,.12*st*(1-ss)].astype(np.float32);j=np.tile([jn['Head'],jn['spine_03'],jn['NewHairL_0'],jn['NewHairR_0']],(len(p),1)).astype(np.uint16);j[w==0]=0
 return j,w
def rawview(data,target=None):
 v={'buffer':0,'byteOffset':len(B),'byteLength':len(data)}
 if target:v['target']=target
 base['bufferViews'].append(v);B.extend(data);B.extend(b'\0'*((-len(B))%4));return len(base['bufferViews'])-1
def acc(a,target,mm=False):
 a=np.ascontiguousarray(a)
 dtype={np.dtype(np.float32):5126,np.dtype(np.uint32):5125,np.dtype(np.uint16):5123}[a.dtype]
 d={'bufferView':rawview(a.tobytes(),target),'componentType':dtype,'count':len(a),'type':'SCALAR'if a.ndim==1 else f'VEC{a.shape[1]}'}
 if mm:d.update(min=np.asarray(a.min(0)).reshape(-1).tolist(),max=np.asarray(a.max(0)).reshape(-1).tolist())
 base['accessors'].append(d);return len(base['accessors'])-1
# Actual original texture and sampler, with native UV1 retained as standard export UV0 (same values).
mat0=copy.deepcopy(g.doc['materials'][pr['material']]);tex0=copy.deepcopy(g.doc['textures'][mat0['pbrMetallicRoughness']['baseColorTexture']['index']]);im0=copy.deepcopy(g.doc['images'][tex0['source']]);view=g.doc['bufferViews'][im0['bufferView']]
img=bytes(g.file.bin[view.get('byteOffset',0):view.get('byteOffset',0)+view['byteLength']]);dims=Image.open(io.BytesIO(img)).size
im0['bufferView']=rawview(img);im0['name']='Original Pilot native strand atlas';tex0['source']=len(base['images']);base['images'].append(im0)
if 'sampler'in tex0:
 sampler=copy.deepcopy(g.doc['samplers'][tex0['sampler']]);tex0['sampler']=len(base['samplers']);base['samplers'].append(sampler)
mat0['pbrMetallicRoughness']['baseColorTexture']={'index':len(base['textures']),'texCoord':0};base['textures'].append(tex0);mat0['name']='Pilot prior native strand atlas (original pigment)';mi=len(base['materials']);base['materials'].append(mat0)
# Reuse old hair node indices for first fourteen pieces; all unrelated node, rig, clips unchanged.
oldNodes=[i for i,n in enumerate(base['nodes'])if n.get('name','').startswith('Hair.') and 'mesh'in n];oldMeshes=[base['nodes'][i]['mesh']for i in oldNodes]
assert len(oldNodes)==14
rootList=base['scenes'][base['scene']]['nodes'];assert all(i in rootList for i in oldNodes)
pairs_record=[];weight_lookup={};rows_generated=0
def chart_tri(nr,nc,sign):
 f=[]
 for r in range(nr-1):
  for c in range(nc-1):
   a=r*nc+c;b=a+1;k=a+nc;d=k+1
   # in (row,col) coordinates, [a,b,d] sign negative
   f.extend([[a,b,d],[a,d,k]])
 f=np.asarray(f,int);return f if sign<0 else f[:,::-1]
def piece_name(a):
 if a==0:return 'Hair.Prior.ScalpSupport'
 if 2<=a<=18:return f'Hair.Prior.RearLeaf.{a//2:02}'
 if 38<=a<=50:return f'Hair.Prior.Fringe.{(a-38)//2+1:02}'
 if a in (52,64):return 'Hair.Prior.TempleCurtain.'+('L'if a==52 else 'R')
 return f'Hair.Prior.UnderOrWisp.{a:02}'
rawN=g.array(at['NORMAL']);wallKey=lambda v:tuple(local[v])+tuple(rawN[v])
for no,(a0,b0) in enumerate(pairs):
 rr0=next(z for z in S['pieceRecords']if z['outerChart']==a0);rr=np.asarray(rr0['selectedRows'],int);cc=np.asarray(rr0['selectedCols'],int)
 qa,qb=charts[a0],charts[b0];gr=np.stack([qa['grid'],qb['grid']]);r,c=gr.shape[1:];ids=[];faces=[]
 for z,ch in enumerate([qa,qb]):
  a=gr[z][np.ix_(rr,cc)].ravel();f=chart_tri(len(rr),len(cc),ch['sign']);faces.extend((f+len(ids)).tolist());ids.extend(a)
 for wall in pairWalls[a0]:
  k=wall['side'];mp={wallKey(gr[z,i,k]):(z,i)for z in [0,1]for i in range(r)}
  wi={mp[wallKey(v)]:int(v)for v in wall['wallIDs']};rs=sorted(set(i for z,i in wi));sel=[i for i in rr if rs[0]<=i<=rs[-1]]
  assert len(sel)>=2
  inv0=wall['F'][0];co=np.array([mp[wallKey(v)]for v in inv0]);sg=int(np.sign(np.linalg.det(co[1:]-co[0])))
  ix=[wi[z,i]for z in [0,1]for i in sel];wf=chart_tri(2,len(sel),sg);faces.extend((wf+len(ids)).tolist());ids.extend(ix)
 ids=np.asarray(ids,int);ff=np.asarray(faces,np.uint32);pp=mapped[ids].astype(np.float32);nn=norm[ids].astype(np.float32);uu=uv[ids].astype(np.float32)
 area=np.linalg.norm(np.cross(pp[ff[:,1]]-pp[ff[:,0]],pp[ff[:,2]]-pp[ff[:,0]]),axis=1)
 keep=area>1e-12;ff=ff[keep];used=np.unique(ff);rv=np.full(len(pp),-1,int);rv[used]=np.arange(len(used));ff=rv[ff].astype(np.uint32);pp,nn,uu,ids=pp[used],nn[used],uu[used],ids[used]
 jj,ww=wireweights(pp)
 for p,j,w in zip(pp,jj,ww):
  k=p.tobytes();val=(j.tobytes(),w.tobytes());assert k not in weight_lookup or weight_lookup[k]==val
  weight_lookup[k]=val
 name=piece_name(a0);attrs={'POSITION':acc(pp,34962,True),'NORMAL':acc(nn,34962),'TEXCOORD_0':acc(uu,34962),'JOINTS_0':acc(jj,34962),'WEIGHTS_0':acc(ww,34962)}
 prim={'attributes':attrs,'indices':acc(ff.ravel(),34963),'material':mi,'mode':4}
 m={'name':name,'primitives':[prim],'extras':{'semanticPart':name,'nativePriorChartIDs':[a0,b0],'retainedSourceRows':rr.tolist(),'retainedSourceCols':cc.tolist(),'actualSourceAtlasUV1':True,'sourcePhysicalShapePrior':True}}
 if no<len(oldNodes):
  ni,me=oldNodes[no],oldMeshes[no];base['meshes'][me]=m;base['nodes'][ni]={'name':name,'mesh':me,'skin':0}
 else:
  ni=len(base['nodes']);me=len(base['meshes']);base['meshes'].append(m);base['nodes'].append({'name':name,'mesh':me,'skin':0});rootList.append(ni)
 pairs_record.append({'name':name,'sourceChartIDs':[a0,b0],'T':len(ff),'V':len(pp),'removedDegenerateT':int((~keep).sum()),'nativeSourceSelectedIds':ids.tolist(),'sameAtlasSelectedUVExact':bool(np.array_equal(uu,uv[ids])),'maxRadialSeatDeltaMM':float(np.linalg.norm(mapped[ids]-P[ids],axis=1).max()*1000),'sourceParamErrorMM':rr0['actualSourceSampleParameterErrorMM']})
 print(name,len(pp),len(ff),int((~keep).sum()),flush=True)
# Compact only unreferenced old fourteen hair accessor spans; all active original nonhair data bytes retained.
usedAcc=set()
for m in base['meshes']:
 for p in m['primitives']:
  usedAcc.update(p['attributes'].values());usedAcc.add(p['indices'])
  for tt in p.get('targets',[]):usedAcc.update(tt.values())
for sk in base['skins']:usedAcc.add(sk['inverseBindMatrices'])
for clip in base['animations']:
 for sa in clip['samplers']:usedAcc.update([sa['input'],sa['output']])
am={i:j for j,i in enumerate(sorted(usedAcc))}
for m in base['meshes']:
 for p in m['primitives']:
  p['attributes']={k:am[v]for k,v in p['attributes'].items()};p['indices']=am[p['indices']]
  if 'targets'in p:p['targets']=[{k:am[v]for k,v in tt.items()}for tt in p['targets']]
for sk in base['skins']:sk['inverseBindMatrices']=am[sk['inverseBindMatrices']]
for clip in base['animations']:
 for sa in clip['samplers']:sa['input']=am[sa['input']];sa['output']=am[sa['output']]
accs=[base['accessors'][i]for i in sorted(usedAcc)]
usedViews={a['bufferView']for a in accs}|{i['bufferView']for i in base['images']};vm={i:j for j,i in enumerate(sorted(usedViews))};nb=bytearray();bv=[]
for i in sorted(usedViews):
 v=copy.deepcopy(base['bufferViews'][i]);o=v.get('byteOffset',0);size=v['byteLength'];v['byteOffset']=len(nb);nb.extend(B[o:o+size]);nb.extend(b'\0'*((-len(nb))%4));bv.append(v)
for a in accs:a['bufferView']=vm[a['bufferView']]
for i in base['images']:i['bufferView']=vm[i['bufferView']]
base['accessors']=accs;base['bufferViews']=bv;base['buffers']=[{'byteLength':len(nb)}]
base['asset']['generator']+=' · prior-assisted exact native chart resampling'
js=json.dumps(base,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();js+=b' '*((-len(js))%4);out=b'glTF'+struct.pack('<II',2,12+8+len(js)+8+len(nb))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(nb),b'BIN\0')+nb;path=D/'stage/pilot-prior-assisted.glb';path.write_bytes(out)
# Actual reimport confirms all old nonhair source native attribute/index/morphs, materials and rig clips.
outG=PosedGLB(path);oldSurfaces={a[2]:a[3]for a in ng.surfaces()if not a[2].startswith('Hair.')};newSurfaces={a[2]:a[3]for a in outG.surfaces()if not a[2].startswith('Hair.')}
assert oldSurfaces.keys()==newSurfaces.keys()
exactCount=0
for name,p in oldSurfaces.items():
 q=newSurfaces[name];assert p['material']==q['material'] and p['mode']==q['mode'] and p['attributes'].keys()==q['attributes'].keys()
 for k,i in p['attributes'].items():assert np.array_equal(ng.array(i),outG.array(q['attributes'][k]));exactCount+=1
 assert np.array_equal(ng.array(p['indices']),outG.array(q['indices']))
 for ss,tt in zip(p.get('targets',[]),q.get('targets',[])):
  for k,i in ss.items():assert np.array_equal(ng.array(i),outG.array(tt[k]))
for a,b in zip(ng.doc['animations'],outG.doc['animations']):
 assert a['name']==b['name'] and a['channels']==b['channels']
 for x,y in zip(a['samplers'],b['samplers']):
  assert x['interpolation']==y['interpolation']
  for k in ['input','output']:assert np.array_equal(ng.array(x[k]),outG.array(y[k]))
assert np.array_equal(ng.array(ng.doc['skins'][0]['inverseBindMatrices']),outG.array(outG.doc['skins'][0]['inverseBindMatrices']))
assert ng.doc['skins'][0]['joints']==outG.doc['skins'][0]['joints'] and base['nodes'][:117]==ng.doc['nodes'][:117]
allParts=outG.parts();tot=sum(len(x.triangles)for x in allParts);assert tot<=60000
receipt={'priorDenseSHA':sha(s),'motionRound2SHA':sha(motion),'candidateSHA':sha(path),'sourceHairT':len(F),'selectedNativeHairT':sum(x['T']for x in pairs_record),'fullCandidateT':tot,'componentCount':len(pairs_record),'actualSourceTextureSHA':hashlib.sha256(img).hexdigest(),'actualSourceTextureDimensions':dims,'sourceAtlasUV1ExactSelected':True,'nonHairPartCount':len(oldSurfaces),'nonHairNativeAttributeExactCount':exactCount,'allNonHairIndexMorphRigAnimationExact':True,'sameCoincidentRestWeightTupleCount':len(weight_lookup),'radialSeat':{'centerM':mid.tolist(),'azimuthCount':len(phi),'polarCount':len(theta),'validPairedRays':int(valid.sum()),'totalRays':int(valid.size),'measuredNativeRawDepthDifferenceMM':[float(np.nanmin(rn-ro)*1000),float(np.nanmax(rn-ro)*1000)],'smoothedFieldRangeMM':[float(smoothed.min()*1000),float(smoothed.max()*1000)],'constantUpperAllowanceMM':2.8,'actualMaxPointDisplacementMM':float(np.linalg.norm(mapped-P,axis=1).max()*1000),'jacobianMinDet':float(det.min()),'sourceKnownHosts':'old actual Face/0, new actual donor skin/ear/neck/nose, no image per-angle fit'},'parts':pairs_record,'clockUTC':time.strftime('%FT%TZ',time.gmtime()),'runtimeSecondsAfterSourceRead':time.monotonic()-start,'scope':'new actual mesh uses existing prior real source hair shape and original atlas, adapts upper physical host only, same approximate native torso hanging field; original donor face and all current nonhair geometry retained; old native dynamic hair rig not transferred; no art pass implied'}
(D/'stage/prior-assisted-receipt.json').write_text(json.dumps(receipt,indent=2));print('FINAL',receipt['candidateSHA'],tot,receipt['selectedNativeHairT'],receipt['radialSeat'],receipt['runtimeSecondsAfterSourceRead'],flush=True)
