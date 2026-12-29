"""Actual Manju role head adaptation. Existing native CC0 topology retained;
role-specific support from real generated turntable, not ground truth. Native
morphs transported F(P+d)-F(P). Prior body B retained except actual neck cap."""
from pathlib import Path
import sys,json,hashlib,struct,copy,io,time,math
from collections import Counter,defaultdict
import numpy as np
from scipy.interpolate import PchipInterpolator,UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from PIL import Image
D=Path(__file__).parent
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
S=Path(__import__('os').path.expandvars('${ANIMAKE_DONOR_WORK}'))
sys.path[:0]=[str(S),str(R/'base/qa')]
from donor_probe import patch_assets,mesh_data,components,raw_zip
from posed_glb import PosedGLB
T0=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'))
assert sha(base)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
d=mesh_data(raw)['Body']; cs=components(d['P'],d['F']);tmap=np.repeat(np.arange(len(d['F'])),[len(q)-2 for q in d['F']]); C0=cs[0]; P=d['P'];I=d['T']; main=np.isin(tmap,C0['rawFaceIndices']); skinT=I[main];MP=P[C0['rawVIndices']]
y0,y1=MP[:,1].min(),MP[:,1].max();H0=y1-y0
# Whole body art gauge source crown-to-chin; preserve common world body scale.
H=.273; crown=1.61064; chin=crown-H; factor=H/H0
Tsrc=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz')); pre=json.loads(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')).read_text())
assert sha(Tsrc)==pre['acquisition_sha256'];a=np.load(Tsrc);axis=pre['global_alignment']['axis'];off=pre['global_alignment']['rigid_x_offset_px'];sourceTop=pre['crown_common_raw_crop_y'];sH=520
# Map native physical height to observed feature vertical stations; source roll and asymmetric
# face are display cues, symmetric native rig deliberately not distorted per angle.
tK=np.array([0,.18,.40,.53,.60,.684,.79,.867,.94,1.])
tV=np.array([0,.18,.40,.565,.655,.745,.83,.895,.954,1.])
vf=PchipInterpolator(tK,tV)
def row_cut(y):
 Q=P[skinT];r=[]
 for ia,ib in [(0,1),(1,2),(2,0)]:
  a,b=Q[:,ia],Q[:,ib]; ok=(a[:,1]-y)*(b[:,1]-y)<0
  r.append(a[ok]+((y-a[ok,1])/(b[ok,1]-a[ok,1]))[:,None]*(b[ok]-a[ok]))
 return np.concatenate(r)
def maskrow(f,q):
 n=np.flatnonzero(a['frames']==f)[0];m=a['mask'][n];v=np.where(m[int(round(sourceTop+q*sH))])[0]
 if len(v)<4:raise ValueError('no source row')
 return v[[0,-1]]+.5
# Profile side support from actual f70,f90 (~-87.7/+88.3); front cheek trace from actual f0 separated from pinna via previous manually read landmarks.
notes=json.loads(Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_REBUILD_WORK}/notes.json')).read_text())
cheek=np.array(notes['front']['cheek.R']);cheekT=(cheek[:,1]-40-sourceTop)/sH;cheekWidth=(axis+60-cheek[:,0])*H/sH
qnodes=np.array([.045,.10,.18,.26,.34,.42,.50,.57,.62,.68,.73,.78,.83,.88,.92,.95])
observationRows=[]; X=[]; SZ=[]; Z=[]
for t in qnodes:
 q=float(vf(t)); points=row_cut(y1-t*H0)
 xmin,xmax=points[:,0].min(),points[:,0].max();zmin,zmax=points[:,2].min(),points[:,2].max()
 front=maskrow(0,q);fx=(front[1]-front[0])*H/sH/2
 # source cheek trace replaces width contaminated by ear silhouette; after last point near chin extrapolate via native profile.
 if q>.55:
  fx0=(float(np.interp(q,cheekT,cheekWidth)) if q<=cheekT[-1] else float(cheekWidth[-1]) * math.sqrt(max(1-q,.003)/max(1-cheekT[-1],.003)))
  w=np.clip((q-.55)/.045,0,1);fx=(1-w)*fx+w*fx0
 X.append(np.clip(fx/(max(abs(xmin),abs(xmax))*factor),.72,1.32))
 zs=[]
 for f in [70,90]:
  lo,hi=maskrow(f,q);th=math.radians(float(a['yaw'][f]));cx=axis+off*math.cos(th)
  r=(np.array([lo,hi])-cx)*H/sH/-math.sin(th)
  zs.append(sorted(r))
 zobs=np.mean(zs,axis=0)
 zscale=np.clip((zobs[1]-zobs[0])/max((zmax-zmin)*factor,1e-6),.70,1.30)
 # At lower face the visible back support can be neck, not donor face; weaken shift.
 zmid=np.mean(zobs);dn=(zmid-((zmin+zmax)/2-.02183)*factor*zscale)
 SZ.append(zscale); Z.append(np.clip(dn,-.030,.025))
 observationRows.append({'donorHeightT':t,'targetHeightT':q,'frontHalfWidthMM':fx*1000,'observedSideZMM':(zobs*1000).tolist(),'donorXScaleRelative':float(X[-1]),'donorZScaleRelative':float(zscale),'ZShiftMM':float(Z[-1]*1000)})
# Smooth measured support profile. At chin and bottom neck preserve donor local morphology;
# do not let source rear-neck row force facial profile.
X=np.asarray(X);SZ=np.asarray(SZ);Z=np.asarray(Z)
for arr in [X,SZ,Z]:
 arr[:]=gaussian_filter1d(arr,1.1,mode='nearest')
ids=(qnodes<=.88)
for arr in [SZ,Z]:
 arr[~ids]=arr[ids][-1]
X[qnodes>.88]=np.interp(qnodes[qnodes>.88],[.88,.95],[X[qnodes==.88][0],.86])
# v2 review: reduce transverse depth squeeze/reversal near jaw, mellow the
# sharp donor nasal point and maintain continuous oblique cheek shape.
Z=gaussian_filter1d(Z,2.4,mode='nearest')*.62
SZ=.92+.25*(SZ-.92)

def field(t,x):
 return PchipInterpolator(np.r_[0,qnodes,1],np.r_[x[0],x,x[-1]],extrapolate=False)(np.clip(t,0,1))
from eye_contract import make_disks,target_rim,harmonic,optic_patch,upper_lash,expression_rim,eye_warp,physical_liner
# Profile source support (f70/f90 true masks, approximate yaw) used as smooth
# max-front baseline with localized observed nasal apex, distinct cheek curvature.
pal=json.loads((D/'source-palette-and-profile.json').read_text())
biasSpline=PchipInterpolator(pal['sourceProfileT'],np.array(pal['nativeV4ProfileDeficitMm'])*.001)
def profile_bias(x,y):
 t=np.clip((crown-np.asarray(y))/H,0,1);w=np.clip((t-.44)/.07,0,1);b=biasSpline(np.clip(t,.44,1))*w;sig=.050-.020*np.exp(-((t-.78)/.09)**2);fade=np.clip((.84-t)/.065,0,1);fade=fade*fade*(3-2*fade);return b*np.exp(-(np.asarray(x)/sig)**2)*fade
depthX=PchipInterpolator([0,.40,.53,.625,.689,.754,.795,.832,.875,.916,.963,1.],
 [ .002,.114,.114,.1045,.1009,.102,.105,.103,.101,.095,.088,.081])
def target_depth(x,y):
 t=np.clip((crown-np.asarray(y))/H,0,1);xx=np.asarray(x)
 u=np.clip(abs(xx)/.108,0,1.5)
 return depthX(t)-.050*u*u-.006*u**4 + .0080*np.exp(-((t-.780)/.045)**2-(xx/.024)**2)+profile_bias(xx,y)
def deform(p):
 p=np.asarray(p,float);t=np.clip((y1-p[:,1])/H0,0,1);q=vf(t)
 x=p[:,0]*factor*field(t,X);y=crown-H*q
 z=(p[:,2]-.02183)*factor*field(t,SZ)+field(t,Z)
 # Subtle Manju oral width and restrained nose projection, only front local
 # physical fields. Preserve rest of cheek/cranium.
 front=np.clip((p[:,2]-.054)/.040,0,1)
 mouth=np.exp(-((t-.875)/.045)**2)*np.exp(-(p[:,0]/.030)**2)*front
 x*=1-.31*mouth
 nose=np.exp(-((t-.685)/.07)**2)*np.exp(-(p[:,0]/.014)**2)*front
 z-=.009*nose
 # Periorbital field: gentle upward outer canthus tilt. Shared for physical
 # skin, lashes and optics, no per-mesh image-plane transform.
 eye=np.exp(-((t-.62)/.13)**4)*np.exp(-((np.abs(p[:,0])-.042)/.038)**4)*front
 y+=.0035*eye*np.clip((np.abs(p[:,0])-.041)/.026,-1,1)

 # Broad anterior support correction restricted to natural front skin
 # carrier, not posterior head/neck and not image view warp.
 q0=np.clip((t-.44)/.12,0,1);q1=np.clip((1.03-t)/.09,0,1)
 q0=q0*q0*(3-2*q0);q1=q1*q1*(3-2*q1)
 fw=np.clip((p[:,2]-.043)/.029,0,1);fw=fw*fw*(3-2*fw)
 w=.83*q0*q1*fw*np.clip((.118-np.abs(x))/.035,0,1)
 z=(1-w)*z+w*target_depth(x,y)+(1-w)*profile_bias(x,y)*fw*.72
 return np.c_[x,y,z]
Q=deform(P)
# Restrict native parts to actual visible anatomical pieces plus oral, not stacked
# alternate symbols and hidden face overlays. Exact source UV is retained.
parts={0:'craniofacial-skin',2:'ear.L',3:'ear.R',5:'tongue',31:'teeth.upper',34:'brow.L',35:'brow.R'}
# Ear modification is a coherent attachment-local shrink around the inboard hinge.
# Source target ears are compact, not native donor's broad point.
def part_deform(p,k):
 o=deform(p)
 if k in (2,3):
  sign=1 if k==2 else -1; s=abs(p[:,0]);w=np.clip((s-.066)/.028,0,1);w=w*w*(3-2*w)
  c=deform(np.array([[sign*.072,1.256,.025]]))[0]
  o[:,0]=o[:,0]-.009*sign*w
  o[:,1]=o[:,1]+(c[1]-o[:,1])*.33*w
  o[:,2]=o[:,2]+(c[2]-o[:,2])*.23*w
 if k in (34,35):o[:,1]-=.007
 if k==31:o[:,2]-=.002
 return o
# R6 around true native eye socket center: exact connected artist disk.
eyes,skinFaceIDs,graph=make_disks(P,d['F'],C0['rawFaceIndices'])
neutralMouth=.10*d['shapes']['DEBAG_mouth_OPEN']
unmodified=part_deform(P+neutralMouth,0)
constraints={}
for e in eyes:
 xy=np.asarray(notes['front']['eye.'+e['side']],float)
 xy=np.c_[(xy[:,0]-60-axis)*H/sH,crown-(xy[:,1]-40-sourceTop)*H/sH]
 e['sourceXY']=xy;e['targetRim']=target_rim(unmodified,e['rim'],xy,target_depth)
 for v,p0 in zip(e['rim'],e['targetRim']):constraints[int(v)]=p0-unmodified[v]
restD,eyeSolve=harmonic(unmodified,graph,constraints,depth=4)
restSkin=unmodified+restD
for e in eyes:assert np.max(abs(restSkin[e['rim']]-e['targetRim']))<1e-12
skinKeep=np.isin(tmap,list(skinFaceIDs));skinActualI=I[skinKeep]
# True geometric authored blink and smile near-closure, same physical rim ID.
expr={}
for style,sm in [('blink',False),('EYE_smile',True)]:
 c={}
 for e in eyes:
  r=e['targetRim'];q=expression_rim(r,sm);e[style]=q
  for v,p0,p1 in zip(e['rim'],r,q):c[int(v)]=p1-p0
 dd,rr=harmonic(restSkin,graph,c,depth=4);expr[style]=dd
# Export existing native B body, retaining all scene non-head geometry; remove old
# optical/hair nodes and stale meshes from scene; preserve bone and animation IDs.
m=PosedGLB(base);doc=copy.deepcopy(m.doc);buf=bytearray(m.file.bin)
scene=doc['scenes'][doc.get('scene',0)]
remove=[n for n in scene['nodes'] if n in range(0,4) or n in range(57,85)]
scene['nodes']=[n for n in scene['nodes'] if n not in remove]
for n in remove:doc['nodes'][n]={'name':f'Unused old component {n}'}
assert all(ch['target']['node'] not in remove for a0 in doc['animations'] for ch in a0['channels'])
def add(A,typ,ctype=5126,bounds=False,target=None):
 dt={5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[ctype]
 A=np.ascontiguousarray(A,dtype=dt);buf.extend(b'\0'*(-len(buf)%4));off=len(buf);data=A.tobytes();buf.extend(data);v=len(doc['bufferViews']);bv=dict(buffer=0,byteOffset=off,byteLength=len(data)); 
 if target:bv['target']=target
 doc['bufferViews'].append(bv);i=len(doc['accessors']);a=dict(bufferView=v,componentType=ctype,count=len(A),type=typ)
 if bounds:a['min']=A.reshape(len(A),-1).min(0).tolist();a['max']=A.reshape(len(A),-1).max(0).tolist()
 doc['accessors'].append(a);return i
def linear(c):
 s=np.asarray(c,float)/255;return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def material(name,color,tex=None,alpha=False):
 mi=len(doc['materials']);a=dict(name=name,pbrMetallicRoughness=dict(baseColorFactor=[*linear(color),1.],metallicFactor=0.,roughnessFactor=.85),doubleSided=True)
 if tex is not None:a['pbrMetallicRoughness']['baseColorTexture']=dict(index=tex)
 if alpha:a['alphaMode']='MASK';a['alphaCutoff']=.33
 doc['materials'].append(a);return mi
# Use lawful donor anatomy atlas as UV/pigment starting map, explicitly transform
# color regions toward actual role. No source pixels copied from Manju video.
from zipfile import ZipFile
with ZipFile(S/'private/akane_ver1.0.zip') as z:
 nm=next(x for x in z.namelist()if x.endswith('/TEX/EX3_Body1.png'));atlasRaw=z.read(nm)
at=Image.open(io.BytesIO(atlasRaw)).convert('RGBA').resize((2048,2048),Image.Resampling.LANCZOS);im=np.array(at);rgb=im[:,:,:3].astype(float);Y,Xp=np.mgrid[:2048,:2048];U=(Xp+.5)/2048;V=1-(Y+.5)/2048
# Face/ears warm skin pigment: mild saturation adjustment and match body.
skin=(rgb[:,:,0]>180)&(rgb[:,:,1]>100)&(rgb[:,:,2]>50)&(rgb[:,:,1]>.55*rgb[:,:,0])&(V>.40)
earRegion=(V>.435)&(V<.515)&(((U>.299)&(U<.415))|((U>.584)&(U<.698)))
rgb[skin&~earRegion]=pal['paleSkin']
rgb[skin&earRegion]=np.clip(rgb[skin&earRegion]*[.98,1.04,1.07]+[4,10,10],0,255)
# Lash/brow rectangles source dark cherry -> neutral dark brown-violet.
ink=((V>.525)&(V<.71)&((U<.291)|(U>.710))&(rgb[:,:,0]>rgb[:,:,1]*1.1))
lum=np.mean(rgb[ink],axis=1);rgb[ink]=np.array([43,29,36])+((lum[:,None]-30)*.16)
# Native iris UV islands; preserve actual detailed source mask/pupil, shift red into pink-magenta hue.
eye=(V>.02)&(V<.27)&(U>.332)&(U<.666)&(rgb[:,:,0]>rgb[:,:,1]*1.10)
rgb[eye]=np.clip(rgb[eye]*[1.15,.75,.95]+[24,36,60],0,255)
im[:,:,:3]=np.clip(rgb+.5,0,255).astype('uint8')
bb=io.BytesIO();Image.fromarray(im).save(bb,format='PNG',optimize=True);data=bb.getvalue()
buf.extend(b'\0'*(-len(buf)%4));o=len(buf);buf.extend(data);vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=len(data)));ii=len(doc.setdefault('images',[]));doc['images'].append(dict(bufferView=vi,mimeType='image/png',name='Akane_CC0_anatomy_Manju_color_adaptation'));si=len(doc.setdefault('samplers',[]));doc['samplers'].append(dict(magFilter=9729,minFilter=9987,wrapS=33071,wrapT=33071));ti=len(doc.setdefault('textures',[]));doc['textures'].append(dict(sampler=si,source=ii))
MT=material('Head anatomy CC0 atlas / Manju observed pale pigment',[255,255,255],ti,alpha=True);MC=material('Neck compatible source skin',[246,213,200]);
for k in [MT,MC]:
 doc['materials'][k]['extensions']={'KHR_materials_unlit':{}}
if 'KHR_materials_unlit' not in doc.setdefault('extensionsUsed',[]):doc['extensionsUsed'].append('KHR_materials_unlit') 
def texture_material(name,im):
 data=io.BytesIO();Image.fromarray(im).save(data,format='PNG');rr=data.getvalue()
 buf.extend(b'\0'*(-len(buf)%4));o=len(buf);buf.extend(rr);v=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=len(rr)))
 i=len(doc['images']);doc['images'].append(dict(bufferView=v,mimeType='image/png',name=name))
 t=len(doc['textures']);doc['textures'].append(dict(sampler=si,source=i))
 q=material(name,[255,255,255],t,alpha=False);doc['materials'][q]['extensions']={'KHR_materials_unlit':{}}
 if 'KHR_materials_unlit' not in doc.setdefault('extensionsUsed',[]):doc['extensionsUsed'].append('KHR_materials_unlit')
 return q
def paint_eye(e):
 r=e['targetRim'];lo=r[:,:2].min(0);hi=r[:,:2].max(0);N=512
 Y,X=np.mgrid[:N,:N];u=(X+.5)/N;v=(Y+.5)/N;xx=lo[0]+u*(hi[0]-lo[0]);yy=hi[1]-v*(hi[1]-lo[1])
 # Source observed ruby iris center in original generated f0, manually read
 # from actual visible frames (not pixels copied from the source).
 rawX,rawY= (462,478) if e['side']=='L'else(270,492)
 icx=(rawX-60-axis)*H/sH;icy=crown-(rawY-40-sourceTop)*H/sH
 rx=.0152;ry=.0179
 rr=((xx-icx)/rx)**2+((yy-icy)/ry)**2
 rgb=np.zeros((N,N,3),float)+[255,241,239]
 top=np.clip((yy-(icy+.003))/.019,0,1);rgb-=top[:,:,None]*[15,19,18]
 rad=np.sqrt(rr);vel=np.clip((icy+ry-yy)/(2*ry),0,1)
 dark=np.array([122,46,69]);light=np.array(pal['rubyIrisLight']);irisColor=(1-vel[:,:,None])*dark+vel[:,:,None]*light
 irisColor+=np.exp(-((rad-.72)/.10)**2)[:,:,None]*[12,12,10]
 irisColor*=1-.25*np.clip((rad-.86)/.15,0,1)[:,:,None]
 rgb=np.where((rr<=1)[:,:,None],irisColor,rgb)
 pupil=((xx-icx)/.0037)**2+((yy-(icy+.0011))/.0092)**2<1
 rgb[pupil]=[42,20,34]
 white=((xx-(icx-.0055))/.0022)**2+((yy-(icy+.005))/.0031)**2<1
 rgb[white]=[255,247,247]
 spark=((xx-(icx+.0062))/.0026)**2+((yy-(icy-.009))/.0026)**2<1
 rgb[spark]=[255,208,215]
 mat=texture_material('Manju ruby optical '+e['side'],np.clip(rgb+.5,0,255).astype('uint8'))
 return mat,lo,hi,{'irisCenterXYm':[icx,icy],'irisRadiusM':[rx,ry],'uvBounds':[lo.tolist(),hi.tolist()]}
# Main skin is a physical opaque surface. Preserve donor oral UV region but
# fill alpha-fringe texels with the measured skin palette rather than punch
# invisible holes into the actual face. Other source optical/dental/brow
# parts retain their own alpha usage.
skinIm=im.copy();transparent=skinIm[:,:,3]<245;skinIm[transparent,:3]=pal['paleSkin'];skinIm[:,:,3]=255
oralUV=(U<.295)&(V>.747)&(V<.808)&(~transparent)
warm=np.clip((V-.779)/.025,0,1);oralColor=(1-warm[:,:,None])*np.array([80,27,42])+warm[:,:,None]*np.array([146,54,67])
skinIm[oralUV,:3]=oralColor[oralUV].astype('uint8')
MS=texture_material('Manju opaque craniofacial skin + real oral UV',skinIm[:,:,:3]);doc['materials'][MS]['doubleSided']=True
# Exact physical normals calculated from actual deformed geometry; UV duplicated
# only at genuine distinct corner coordinates (no smoothing from stacked alternatives).
def normals(p,f):
 n=np.zeros_like(p);t=p[f];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for k in range(3):np.add.at(n,f[:,k],N)
 n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);return n
def weight(p):
 w=np.clip((p[:,1]-1.34)/.040,0,1);w=w*w*(3-2*w);w=.567+w*.433
 J=np.tile([5,4,0,0],(len(p),1)); W=np.c_[w,1-w,np.zeros((len(p),2))]
 return J,W
morphs=['blink','EYE_smile','DEBAG_mouth_OPEN','smile','eyebrows_upwards','eyebrows_anger']
morphNames=['Blink','EyeSmile','MouthOpen','Smile','BrowRaise','BrowAnger']
nodesNew=[]; partStats=[]; headPhys={};skinPoseXYZ={}
def addprim(name,p,f,uv,n,ji,wt,mat,targets=None,color=None):
 at={'POSITION':add(p,'VEC3',bounds=True,target=34962),'NORMAL':add(n,'VEC3',target=34962),'TEXCOORD_0':add(uv,'VEC2',target=34962),'JOINTS_0':add(ji,'VEC4',5123,target=34962),'WEIGHTS_0':add(wt,'VEC4',target=34962)}
 if color is not None:at['COLOR_0']=add(color,'VEC3',target=34962)
 pr=dict(attributes=at,indices=add(f.reshape(-1),'SCALAR',5125,target=34963),material=mat)
 md=dict(name=name,primitives=[pr]); 
 if targets:
  pr['targets']=[dict(POSITION=add(dp,'VEC3',bounds=True,target=34962),NORMAL=add(dn,'VEC3',target=34962))for dp,dn in targets];md['weights']=[0.]*len(targets);md['extras']={'targetNames':morphNames}
 mind=len(doc['meshes']);doc['meshes'].append(md)
 node=len(doc['nodes']);doc['nodes'].append(dict(name=name,mesh=mind,skin=0));scene['nodes'].append(node);nodesNew.append(node)
 partStats.append(dict(name=name,vertices=len(p),triangles=len(f),morphs=len(targets) if targets else 0));return node
for k,name in parts.items():
 use=skinKeep if k==0 else np.isin(tmap,cs[k]['rawFaceIndices']);f=I[use]; uv=d['TU'][use];vv=np.unique(f);mp=np.full(len(P),-1,int);mp[vv]=np.arange(len(vv)); ff=mp[f]
 # Native author shape controls establish more horizontal eyes; use
 # exact native per-vertex deltas rather than guessed aperture rings.
 neutral=neutralMouth[vv] if k==0 else np.zeros_like(P[vv])
 native=P[vv]+neutral
 phys=restSkin[vv] if k==0 else part_deform(native,k);nn=normals(phys,ff)
 # Explicit UV V-flip from FBX UV to glTF.
 uv=uv.copy();uv[:,:,1]=1-uv[:,:,1]
 rows=np.c_[ff.reshape(-1),np.round(uv.reshape(-1,2),8)]
 keys,idx,inv=np.unique(rows,axis=0,return_index=True,return_inverse=True);vloc=keys[:,0].astype(int);uvv=keys[:,1:];pf=inv.reshape(-1,3)
 p=phys[vloc];n=nn[vloc];J,W=weight(p)
 if k!=0:W[:]=[1,0,0,0]
 targets=[]
 for key in morphs:
  morph=d['shapes'][key][vv]
  # For actual custom closure on the carved source aperture, other native
  # shape controls still pass through the original source-specific field.
  if key in ('blink','EYE_smile'):
   moves=np.linalg.norm(morph,axis=1)>1e-10
   nat=native.copy();nat[moves]=P[vv][moves]+morph[moves]
  else:
   if k==0 and key=='DEBAG_mouth_OPEN':nat=P[vv]+morph
   elif k==0 and key=='smile':nat=P[vv]+morph+.30*d['shapes']['DEBAG_mouth_OPEN'][vv]
   else:nat=native+morph
  if k==0:
   q=restSkin[vv]+expr[key][vv] if key in expr else part_deform(nat,k)+restD[vv]
  else:q=part_deform(nat,k)
  qn=normals(q,ff);targets.append((q[vloc]-p,qn[vloc]-n))
  if k==0:
   qq=restSkin.copy();qq[vv]=q;skinPoseXYZ[key]=qq
 colors=None
 if k==0:
  # Soft coherent fixed pigment in the true deformed world-rest field;
  # same exact value at duplicate UV coordinates. Not screen paint.
  nativeP=native[vloc];t=np.clip((y1-nativeP[:,1])/H0,0,1)
  blush=np.exp(-((np.abs(nativeP[:,0])-.055)/.022)**2-((t-.735)/.080)**2)*np.clip((nativeP[:,2]-.060)/.027,0,1)
  baseLin=linear(pal['paleSkin']);cheekLin=linear(pal['cheekSkin']);neckLin=linear(pal['neckShade'])
  under=np.clip((-n[:,1]-.12)/.45,0,1)*np.clip((t-.73)/.17,0,1)
  under=under*under*(3-2*under)
  colors=(1-blush[:,None]*.72)*np.ones((len(p),3))+blush[:,None]*.72*(cheekLin/baseLin)
  colors=(1-.72*under[:,None])*colors+.72*under[:,None]*(neckLin/baseLin)

 nid=addprim('new-head.'+name,p,pf,uvv,n,J,W,MS if k==0 else MT,targets,colors)
 headPhys[k]=(phys,ff,vv,nn)
eyeRecords=[]
inkMat=material('Manju thin attached eyeliner',[44,25,35]);doc['materials'][inkMat]['extensions']={'KHR_materials_unlit':{}}
for e in eyes:
 side=e['side'];rr=e['targetRim'];p,f=optic_patch(rr,target_depth);mat,lo,hi,info=paint_eye(e)
 uv=np.c_[(p[:,0]-lo[0])/(hi[0]-lo[0]),(hi[1]-p[:,1])/(hi[1]-lo[1])]
 N=normals(p,f);J,W=weight(p);W[:]=[1,0,0,0]
 tg=[]
 for key in morphs:
  if key in expr:
   # Preserve width and shape of the real rim. Compress physical optical
   # patch into a thin near-closed surface, not alpha/crossfade.
   qq=eye_warp(p,rr,key=='EYE_smile');assert np.max(abs(qq[:len(rr)]-e[key]))<1e-12
  else:qq=p.copy()
  tg.append((qq-p,normals(qq,f)-N))
 addprim('new-head.eye-optical-'+side,p,f,uv,N,J,W,mat,tg)
 lp,li,parent,bary,upper,linerSupport=physical_liner(rr,restSkin,skinActualI,side)
 LN=normals(lp,li);LU=np.c_[np.linspace(0,1,len(lp)),np.zeros(len(lp))];LJ,LW=weight(lp);LW[:]=[1,0,0,0];ltargets=[]
 for key in morphs:
  qp=np.einsum('ni,nij->nj',bary,skinPoseXYZ[key][parent]);qp[:,2]+=.00048
  ltargets.append((qp-lp,normals(qp,li)-LN))
 addprim('new-head.upper-eyeliner-'+side,lp,li,LU,LN,LJ,LW,inkMat,ltargets)
 eyeRecords.append(dict(side=side,actualOriginalDonorRemovedQuads=len(e['faceIDs']),rimOriginalIDs=e['rim'].tolist(),actualSourceXYm=e['sourceXY'].tolist(),actualRimM=rr.tolist(),opticTriangles=len(f),lashTriangles=len(li),upperRimIDs=upper.tolist(),actualLinerSupport=linerSupport,**info))
# Attach neck to existing actual B body by true open rim (remove only exact planar cap eight T).
row=next(x for x in m.surfaces()if x[2]=='skin.shared-body-field/0');orig=row[3];attrs={k:m.array(v)for k,v in orig['attributes'].items()};bp=attrs['POSITION'];bi=m.array(orig['indices']).reshape(-1,3)
cap=(bp[bi][:,:,1]>1.3399).all(1);assert cap.sum()==8;bi2=bi[~cap];doc['meshes'][doc['nodes'][row[0]]['mesh']]['primitives'][row[1]]['indices']=add(bi2.reshape(-1),'SCALAR',5125,target=34963)
def rim(f):
 E=defaultdict(list)
 for t in f:
  for u,v in zip(t,np.roll(t,-1)):E[tuple(sorted([int(u),int(v)]))].append((int(u),int(v)))
 bd=[v[0]for v in E.values()if len(v)==1];nxt={u:v for u,v in bd};assert len(nxt)==len(bd)
 allloops=[];left=set(nxt)
 while left:
  a0=min(left);l=[a0];y=nxt[a0]
  while y!=a0:l.append(y);y=nxt[y]
  left-=set(l);allloops.append(np.array(l))
 if len(allloops)>1:return min(allloops,key=lambda q:hp[q,1].mean())
 return allloops[0]
bids=rim(bi2);hp,hf,hv,hn=headPhys[0];hids=rim(hf);assert len(bids)==10 and len(hids)==28
# Both ring angular order from actual rim. Preserve exact edge orientation from host
# and donor; choose zipper by normalized polar correspondence. 
def sorted_ring(p,ids):
 c=p[ids][:,[0,2]].mean(0);ang=np.arctan2(p[ids,0]-c[0],p[ids,2]-c[1]);ix=np.argsort(ang);return ids[ix],ang[ix]
# Preserve the actual directed boundary cycle; polar sorting interior-grid
# cap boundary vertices can reorder a concave rim. Orient bottom reversed and
# top original for connector outward edge consistency. Rotate both at front.
def cycle_parameter(p,ids):
 pts=p[ids];c=pts[:,[0,2]].mean(0);theta=np.arctan2(pts[:,0]-c[0],pts[:,2]-c[1])
 start=int(np.argmin(abs(theta+np.pi*.99)))
 ids=np.roll(ids,-start);v=p[ids];arc=np.r_[0,np.cumsum(np.linalg.norm(np.roll(v,-1,axis=0)-v,axis=1))]
 return ids,arc[:-1]/arc[-1]*2*np.pi
bids,ba=cycle_parameter(bp,bids[::-1]);hids,ha=cycle_parameter(hp,hids)
# Donor lower neck boundary physically y > body top; report exact.
low=bp[bids].copy();up=hp[hids].copy();p=np.r_[low,up];nb,nu=len(low),len(up)
# Use merge angular events, shared directed edge consistency.
b0=u0=0;F=[]
for i in range(nb+nu):
 nextb=ba[(b0+1)%nb]+(2*np.pi if b0+1>=nb else 0) if b0<nb else 10
 nextu=ha[(u0+1)%nu]+(2*np.pi if u0+1>=nu else 0) if u0<nu else 10
 if nextb<=nextu:
  F.append([b0%nb,(b0+1)%nb,nb+u0%nu]);b0+=1
 else:
  F.append([b0%nb,nb+(u0+1)%nu,nb+u0%nu]);u0+=1
assert b0==nb and u0==nu
F=np.array(F);# Body rim directed edge orientation should be opposite in connector.
def directed(f,x,y):return np.any((f==x)&(np.roll(f,-1,axis=1)==y))
if directed(bi2,int(bids[0]),int(bids[1]))==directed(F,0,1):F=F[:,::-1]
assert all(directed(bi2,int(bids[i]),int(bids[(i+1)%nb]))!=directed(F,i,(i+1)%nb)for i in range(nb))
assert all(directed(hf,int(hids[i]),int(hids[(i+1)%nu]))!=directed(F,nb+i,nb+(i+1)%nu)for i in range(nu))
jn,wn=weight(up);ji=np.r_[attrs['JOINTS_0'][bids],jn];wt=np.r_[attrs['WEIGHTS_0'][bids],wn]
nn=np.r_[attrs['NORMAL'][bids],hn[hids]]
uv=np.c_[(np.arctan2(p[:,0],p[:,2])+np.pi)/(2*np.pi),np.clip((p[:,1]-1.34)/.06,0,1)]
addprim('new-head.neck-true-seam',p,F,uv,nn,ji,wt,MC)
# Native GLTF animations (actual transported mesh delta, not image crossfade).
for ki,name in enumerate(morphNames):
 times=add(np.array([0,.18,.36,.54,.72,1.]),'SCALAR',bounds=True); w=np.zeros((6,len(morphNames)));w[:,ki]=[0,.45,1.,1.,.45,0]
 val=add(w.reshape(-1),'SCALAR');ch=[dict(sampler=0,target=dict(node=n,path='weights'))for n in nodesNew if doc['meshes'][doc['nodes'][n]['mesh']].get('weights')]
 doc['animations'].append(dict(name=name+' and return',samplers=[dict(input=times,output=val,interpolation='LINEAR')],channels=ch))
# Remove unused mesh definitions so counts are true throughout JSON; original
# BIN/accessor IDs preserved for unrelated resources.
used=sorted({n['mesh']for n in doc['nodes']if 'mesh'in n});meshMap={x:i for i,x in enumerate(used)}
doc['meshes']=[doc['meshes'][k]for k in used]
for n in doc['nodes']:
 if 'mesh'in n:n['mesh']=meshMap[n['mesh']]
doc['asset']['generator']='Animake native Manju round2; CC0 adapted Akane anatomical topology + verified shared body'
doc['buffers'][0]['byteLength']=len(buf);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf)
# buffer length declaration is set before padding (GLB permits <=3 byte pad).
out=D/'head-body-v6.glb';out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(js)+len(buf)+28,len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
# Auxiliary actual physical donor coordinates for paired hair support.
np.savez_compressed(D/'head-support-v6.npz',P=hp,F=hf,earL=headPhys[2][0],earR=headPhys[3][0])
rec={'sourceCC0FBXSHA256':hashlib.sha256(raw).hexdigest(),'sourceCC0AtlasSHA256':hashlib.sha256(atlasRaw).hexdigest(),'baseBodySHA256':sha(base),'outputSHA256':sha(out),'fit':'native donor support-row width/profile adaptation, manually bounded smooth fields, approximate source-only yaw, no held fit; f0/f70/f90 and real annotated cheek','crownM':crown,'crownChinH':H,'sourceObservationRows':observationRows,'tK':tK.tolist(),'tV':tV.tolist(),'smoothX':X.tolist(),'smoothSZ':SZ.tolist(),'smoothZ':Z.tolist(),'parts':partStats,'actualEyeContracts':eyeRecords,'eyeCarrierHarmonic':eyeSolve,'eyeSkinRemovedTriangles':int(main.sum()-skinKeep.sum()),'bodyCapRemovedTriangles':int(cap.sum()),'neckRimCounts':[int(nb),int(nu)],'neckRimYRanges':[[float(low[:,1].min()),float(low[:,1].max())],[float(up[:,1].min()),float(up[:,1].max())]],'seconds':time.monotonic()-T0}
new=PosedGLB(out);ps=new.parts();rec.update(activeTriangles=sum(len(p.triangles)for p in ps),activeParts=len(ps),nativeClips=[a['name']for a in new.doc['animations']]);(D/'head-body-v6-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps({k:v for k,v in rec.items()if k not in ('sourceObservationRows','parts')},indent=2),flush=True)
