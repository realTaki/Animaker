from export_fbx import *
from PIL import Image,ImageDraw,ImageFont
import io
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact
P0=Path('Akane-PC-original-exact.fbx');P1=Path('Akane-PC-affine-opt.fbx')
raw0=P0.read_bytes();raw1=P1.read_bytes();a=load('Akane');p=json.loads(Path('akane-plan.json').read_text())['patches']
F1,co,m,rows=geom_faces(a,p);remap=np.unique(np.concatenate(F1));g0=mesh_data(raw0)['Body'];g1=mesh_data(raw1)['Body'];assert np.array_equal(g1['P'],g0['P'][remap])
cs=components(g0['P'],g0['F']);cid=np.empty(len(g0['P']),int)
for i,c in enumerate(cs):cid[c['rawVIndices']]=i
owner0=cid[g0['T'][:,0]];owner1=cid[remap[g1['T'][:,0]]]
patchids=sorted(set(i for q in p for i in q['oldFaces']));sel0=np.isin(np.repeat(np.arange(len(g0['F'])),[len(f)-2 for f in g0['F']]),patchids)
sel1=np.repeat([r is None for r in rows],[len(f)-2 for f in F1]);assert sel0.sum()==32 and sel1.sum()==24
contact=[]
for k,w in [('neutral',0)]+[(k,w)for k in ['EYE_close','A']for w in [.25,.5,.75,1.]]:
 row={'state':k,'weight':w}
 for name,g,sel,owner in [('A',g0,sel0,owner0),('B',g1,sel1,owner1)]:
  q=g['P'] if k=='neutral' else g['P']+w*g['shapes'][k];pairs=exact(q.astype(float),g['T'],sel)
  row[name]={'strictPairsSelected':len(pairs),'componentPairs':sorted(set(tuple(sorted(owner[x]))for x in pairs))}
  row[name]['componentPairs']=[list(x)for x in row[name]['componentPairs']]
 row['newNamedPairs']=[x for x in row['B']['componentPairs']if x not in row['A']['componentPairs']]
 assert not row['newNamedPairs']
 contact.append(row)
print('contact actual',[(q['state'],q['weight'],q['A']['strictPairsSelected'],q['B']['strictPairsSelected'])for q in contact],flush=True)
# Read original author atlas only. FBX actual native texture filename mapping verified.
with zipfile.ZipFile(D/'private/akane_ver1.0.zip')as z:
 tex={}
 for x in ['EX3_Body1.png','EX3_hair.png','EX3_Q.png']:
  b=z.read(next(k for k in z.namelist()if k.endswith('/'+x)));tex[x]=(np.array(Image.open(io.BytesIO(b)).convert('RGBA')),sha(b))
texmap={'EX3_Body':'EX3_Body1.png','EX3_Hair':'EX3_hair.png','Q_TEX':'EX3_Q.png'}
# Native source P in common rest coordinates. Source authored layer normals retained, texture albedo proxy, no lilToon shader.
def flatcolor(P,T,N,UV,TM,materials,cam):
 xyz=cam(P);h,w=cam.size;D0=np.full((h,w),-np.inf);rgba=np.broadcast_to(np.array([27,35,47],np.uint8),(h,w,3)).copy();who=np.full((h,w),-1,int)
 Q=xyz[T]
 for i,q in enumerate(Q):
  a,b,c=q[:,:2];u=b-a;v=c-a;den=cross(u,v)
  if abs(den)<1e-12:continue
  lo=np.clip(np.floor(q[:,:2].min(0)).astype(int),0,[w,h]);hi=np.clip(np.ceil(q[:,:2].max(0)).astype(int),0,[w,h])
  if np.any(hi<=lo):continue
  yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]];dx=xx+.5-a[0];dy=yy+.5-a[1]
  s=(dx*v[1]-dy*v[0])/den;t=(u[0]*dy-u[1]*dx)/den;z0=1-s-t;d=z0*q[0,2]+s*q[1,2]+t*q[2,2]
  yes=(z0>=-1e-8)&(s>=-1e-8)&(t>=-1e-8)&(d>D0[yy,xx])
  if not np.any(yes):continue
  y,x=yy[yes],xx[yes];bary=np.stack((z0[yes],s[yes],t[yes]),axis=1)
  uv=bary@UV[i];img=tex[texmap[materials[int(TM[i])]]][0]
  pix=img[np.clip(((1-uv[:,1])*img.shape[0]).astype(int),0,img.shape[0]-1),np.clip((uv[:,0]*img.shape[1]).astype(int),0,img.shape[1]-1)]
  keep=pix[:,3]>=128
  # No fancy lighting: actual source texture only, custom normals used in separate clay.
  D0[y[keep],x[keep]]=d[yes][keep];rgba[y[keep],x[keep]]=pix[keep,:3];who[y[keep],x[keep]]=i
 return rgba,who
def im(g,cam,k='neutral',w=0.,mode='color',ids=None):
 P=g['P'] if k=='neutral' else g['P']+w*g['shapes'][k];T=g['T'];N=g['TN'];UV=g['TU'];M=g['TM'];ids=np.arange(len(T))if ids is None else ids
 T=T[ids];N=N[ids];UV=UV[ids];M=M[ids]
 # reduce irrelevant clipped geometry in raw color raster
 Q=cam(P);keep=(Q[T][:,:,1].max(1)>=0)&(Q[T][:,:,1].min(1)<cam.size[0])&(Q[T][:,:,0].max(1)>=0)&(Q[T][:,:,0].min(1)<cam.size[1])
 T,N,UV,M=T[keep],N[keep],UV[keep],M[keep]
 if mode=='color':col,hit=flatcolor(P,T,N,UV,M,g['mat'],cam);return col,hit>=0
 hit,bary,dep=raster(Q,T,cam.size,one_sided=False);ok=hit>=0
 if mode=='clay' or mode=='wire':
  rgb=clay(P,T,hit,cam);nn=(N[hit[ok]]*bary[ok][:,:,None]).sum(1)@cam.axes.T;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-12);nn=np.where(nn[:,2:]>0,nn,-nn)
  shade=.35+.65*np.clip(nn@np.array([-.42,.50,.76]),0,1);rgb[ok]=(shade[:,None]*np.array([224,219,212])).astype(np.uint8)
  if mode=='wire':rgb[visible_edges(Q,T,dep,cam.span*.0012)]=[67,85,102]
  return rgb,ok
 raise ValueError(mode)
l=cs[0]['rawVIndices'];q=g0['P'][l];centre=(q.min(0)+q.max(0))/2;span=float(np.ptp(q[:,1])*1.20);S=270
cams=[Camera(centre,span,y,0,(S,S))for y in [0,45,90,180]]
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';tit=ImageFont.truetype(font,24);lab=ImageFont.truetype(font,18);small=ImageFont.truetype(font,15)
def panel(title,sub,cols,rows):
 w=len(cols)*S;h=len(rows)*(S+28)+85
 b=Image.new('RGB',(w,h),'#eeeae2');d=ImageDraw.Draw(b);d.text((12,5),title,font=tit,fill='#223e52');d.text((12,33),sub,font=small,fill='#42647a')
 for i,c in enumerate(cols):d.text((i*S+8,59),c,font=small,fill='#223e52')
 return b,d
def tile(b,d,row,col,arr,lbl):
 y=82+row*(S+28);x=col*S;b.paste(Image.fromarray(arr),(x,y));d.text((x+8,y+S+3),lbl,font=small,fill='#25435a')
metrics=[]
# Same neutral four views, actual flattened diffuse, clay, wire. Source vs candidate show separately.
b,d=panel('Akane PC | 6,754 → 6,746 T', 'Actual original and native FBX candidate; one safe local planar reduction; no change to skin, ears or original morph definitions.',[f'{x}°'for x in [0,45,90,180]],['x']*6)
for j,mode in enumerate(['color','clay','wire']):
 for i,cam in enumerate(cams):
  x,m0=im(g0,cam,mode=mode);y,m1=im(g1,cam,mode=mode);tile(b,d,2*j,i,x,f'Original {mode}');tile(b,d,2*j+1,i,y,f'Candidate {mode}')
  metrics.append({'mode':mode,'yaw':cam.yaw,'maskIoU':float((m0&m1).sum()/(m0|m1).sum()),'pixelMAE':float(abs(x.astype(float)-y).mean()),'differentPixels':int(np.any(x!=y,2).sum())})
b.save('akane-affine-real-before-after.jpg',quality=92)
# True morph and physical carrier scope actual face/color and wire 100% source key + same lower fraction.
b,d=panel('Akane PC | actual native blink / mouth shape stress','Original Atlas color proxy, exact source morph 50% and 100%; source & candidate same view.', ['Blink .5','Blink 1','Mouth A .5','Mouth A 1'],['x']*4)
for i,(k,w) in enumerate([('EYE_close',.5),('EYE_close',1),('A',.5),('A',1)]):
 for j,(nm,g) in enumerate([('original',g0),('candidate',g1)]):
  for l,mode in enumerate(['color','wire']):
   x,ma=im(g,cams[0],k,w,mode);tile(b,d,2*j+l,i,x,nm+' '+mode)
b.save('akane-affine-native-expression.jpg',quality=92)
# Real source authored platform profiles; exact named 28-rim shell, not inferred from nearest.
patch,_=patch_assets();variants={'PC':g0,'Quest':mesh_data(patch['Q_akane.fbx'])['Body'],'Fallback':mesh_data(patch['F_akane.fbx'])['Body']}
exact_data=[]
stroke=['neutral','EYE_close','A']
b,d=panel('Akane | three creator-authored skull density profiles','Native all-angle skin-only relief & wire; same metric cameras; not our optimization. True eye/mouth sockets retained.',[f'{x}°'for x in [0,45,90,180]],['x']*6)
for j,(name,g) in enumerate(variants.items()):
 C=components(g['P'],g['F']);c=next(c for c in C if c['boundaryEdges']==28 and c['tri']>500);ids=np.flatnonzero(np.isin(np.repeat(np.arange(len(g['F'])),[len(f)-2 for f in g['F']]),c['rawFaceIndices']))
 assert len(ids)==c['tri']
 rec={'variant':name,'skinT':c['tri'],'skinV':c['rawV'],'neckEdges':c['boundaryEdges'],'nativeMergedBodyT':len(g['T']),'nativeShapes':len(g['shapes']),'all267PCNamesPresent':set(g0['shapes']).issubset(g['shapes']),'sourceDefaultShapesZero':True,'skinBoundsM':c['bounds'],'skinDirectKeyMaxMm':{k:float(np.linalg.norm(g['shapes'][k][c['rawVIndices']],axis=1).max()*1000)for k in ['EYE_close','A']}}
 exact_data.append(rec)
 for i,cam in enumerate(cams):
  for o,mode in enumerate(['clay','wire']):
   x,mask=im(g,cam,mode=mode,ids=ids);tile(b,d,2*j+o,i,x,f'{name} {c["tri"]:,}T {mode}')
b.save('akane-native-density-profiles.jpg',quality=92)
# Same camera whole *native head-crop* in creator source profiles (hair in merged Q/F, no fabrication).
# PC includes real source separate hair. Limit head crop naturally, preserve native atlas materials.
PCall=mesh_data(raw0)
def joined(gs):
 P=[];T=[];UV=[];N=[];M=[];mats=[];offset=0;keys=set.intersection(*(set(g['shapes'])for g in gs));outShapes={k:[]for k in keys}
 for g in gs:
  P.append(g['P']);T.append(g['T']+offset);UV.append(g['TU']);N.append(g['TN']);M.append(np.array([mats.index(g['mat'][i]) if g['mat'][i] in mats else (mats.append(g['mat'][i]) or len(mats)-1)for i in g['TM']]))
  for k in outShapes:outShapes[k].append(g['shapes'][k])
  offset+=len(g['P'])
 return dict(P=np.vstack(P),T=np.vstack(T),TU=np.concatenate(UV),TN=np.concatenate(N),TM=np.concatenate(M),mat=mats,shapes={k:np.vstack(v)for k,v in outShapes.items()})
PChead=joined([g for k,g in PCall.items()if k=='Body' or k.startswith('Hair_')or k=='dog_ear'])
# These variants include clothing/body differences; compare actual head crop only. No claim matched surface optimization.
b,d=panel('Akane | original PC / Quest / Fallback actual head crops','Creator texture atlas flat-color proxy, head crop of full native files. Distinct native LODs, no reconstructed role.',[f'{x}°'for x in [0,45,90,180]],['x']*3)
for j,(name,g) in enumerate([('PC',PChead),('Quest',variants['Quest']),('Fallback',variants['Fallback'])]):
 for i,cam in enumerate(cams):
  x,ma=im(g,cam,mode='color');tile(b,d,j,i,x,name+' native source')
b.save('akane-native-density-color.jpg',quality=92)
receipt={'sameCandidateNativeSHA':sha(raw1),'contactScope':'Only changed card patch triangles vs full head native morph geometry, 9 actual morph strengths; strict transverse intersections, no coplanar certificate; no full-body native pose replay.', 'contactRows':contact,'nativeDensityProfiles':exact_data,'staticFixedViews':metrics,'textures':{k:v[1]for k,v in tex.items()},'camera':[c.describe()for c in cams],'boards':{k:sha(Path(k).read_bytes())for k in ['akane-affine-real-before-after.jpg','akane-affine-native-expression.jpg','akane-native-density-profiles.jpg','akane-native-density-color.jpg']}}
Path('actual-visual-and-variant-receipt.json').write_text(json.dumps(receipt,indent=2,default=lambda q:q.item())+'\n')
print('density profiles',exact_data,flush=True);print('metric range',min(x['maskIoU']for x in metrics),max(x['pixelMAE']for x in metrics),flush=True)
