"""Pilot neutral donor adaptation from real f240,330,420 and source-qualified Akane PC1.1.
Original source topology, texture channels and selected native expression geometry kept; original Pilot-specific low-dimensional transforms."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys,time,io,zipfile,collections
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from PIL import Image
import cv2
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);sys.path.insert(0,str(D/'donor_helpers'))
from donor_probe import patch_assets,mesh_data,components
from scipy.spatial import cKDTree
START=time.monotonic()
sha=lambda b:hashlib.sha256(b).hexdigest()
raw=patch_assets()[0]['PC_akane.fbx'];assert sha(raw)=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
g=mesh_data(raw)['Body'];cs=components(g['P'],g['F']);cid=np.zeros(len(g['P']),int)-1
for i,c in enumerate(cs):cid[c['rawVIndices']]=i
own=cid[g['T'][:,0]]
P=g['P'];T=g['T'];skinT=T[own==0];skinP=P[cs[0]['rawVIndices']]
# One consistent model-space map. Actual front video measurement: 181..687 crown-chin, H=.230 m.
# Native eye opening y stations correspond to explicit observed upper/lower lids. Source profiles side are
# approximate orthographic; f330 and f420 disagree by a few pixels so round smooth controls, not fit every row.
YTOP=1.665;H=.230;scale=H/506
ys=np.array([1.1857164,1.208,1.244,1.254,1.274,1.299,1.337,1.36914289])
yt=YTOP-(np.array([687,616,515,489,461,419,273,181])-181)*scale
yfn=PchipInterpolator(ys,yt,extrapolate=True)
# Width design from actual outline and face/ear separation manually read at semantic bands.
# PCHIP on broad source stations, local orbital re-spacing subsequently independent.
width_px=np.array([[181,0],[230,122],[320,169],[380,173],[440,166],[500,149],[560,135],[620,102],[650,67],[680,20],[687,0]],float)
xprofile=PchipInterpolator(width_px[:,0],width_px[:,1],extrapolate=True)
# Broad sagittal correction from actual source f330 sagittal residuals of first actual native head,
# low anchors rounded to mm (f420 mirror check), not a per-row deformation. Front support rather than nose-height shrink.
depth_rows=np.array([[181,0],[230,-12],[300,-1],[380,5.5],[470,7.5],[518,9.0],[550,4.0],[605,1.5],[650,-2.5],[687,0]],float)
frontdepth=PchipInterpolator(depth_rows[:,0],depth_rows[:,1]/1000)
back_rows=np.array([[181,0],[260,-2.5],[380,-2],[440,3.5],[530,7.5],[575,8.0],[610,2],[630,0],[687,0]],float)
backdepth=PchipInterpolator(back_rows[:,0],back_rows[:,1]/1000)
# exact physical donor section breadth; no synthetic template or using target true hidden geometry.
def section(y):
 q=P[skinT];all=[]
 for a,b in [(0,1),(1,2),(2,0)]:
  p,r=q[:,a],q[:,b];ok=(p[:,1]-y)*(r[:,1]-y)<0;t=(y-p[ok,1])/(r[ok,1]-p[ok,1]);all.extend(p[ok]+(r[ok]-p[ok])*t[:,None])
 return np.asarray(all)
samples=np.array([1.192,1.208,1.227,1.247,1.271,1.291,1.315,1.338,1.359])
sx=[]
for y in samples:
 q=section(y);tx=(YTOP-yfn(y))/scale+181;want=max(1.,float(xprofile(tx)))*scale
 sx.append(np.clip(want/np.max(abs(q[:,0])),.76,1.16))
sxfn=PchipInterpolator(samples,sx,extrapolate=True)
# Broad sagittal field anchored around ear and neck; y-dependent low amplitude front/back shaping.
# Independently constrain nose y only in narrow midline field, preserving actual ocular support/cheek.
def transform(p,ear=False):
 x,y,z=np.asarray(p,float).T;yy=yfn(np.clip(y,ys[0]-.005,ys[-1]+.005));s=sxfn(np.clip(y,samples[0],samples[-1]));X=x*s
 # Eyes narrower than donor, their centers maintained from front source; x angular remap confined to ocular neighborhood.
 # At x=.040, source eye x~.039; donor scales already mostly near exact, shrink outer region slightly around eye.
 e=np.exp(-((y-1.261)/.026)**4)*np.exp(-((z-.079)/.039)**4)
 ax=np.abs(x);cen=.0402
 X+=np.sign(x)*e*(-.10*(ax-cen)*np.exp(-((ax-cen)/.034)**4))
 # Center the original optical and lid geometry with coherent surface transform, not separate camera-facing circles.
 front=np.clip((z-.025)/.050,0,1);front=front*front*(3-2*front)
 nasal=np.exp(-(x/.017)**2-((y-1.244)/.020)**2)*front
 Y=yy-.0095*nasal
 # Broad depth chosen from f330/f420 profile; side nose near .100, rear at -.099.
 Z=(z-.0208)*1.20-.0068
 # Slightly flatten broad anterior lower cheek, raise source chin front depth, no narrow hard strip.
 Z+=.0055*np.exp(-((y-1.204)/.028)**2)*front
 Z-=.0025*np.exp(-((y-1.256)/.030)**2)*np.exp(-((np.abs(x)-.044)/.032)**2)*front
 # Native neck rim is deliberately separate from original Pilot carrier. Restrict back neck taper, not entire jaw.
 nape=np.exp(-((y-1.202)/.016)**2)*np.clip((.065-z)/.045,0,1)
 # posterior neck opening must be wide enough for measured body neck, not a pinched hole.
 X*=1+.40*nape
 Z+=nape*(.006+.50*(Z+.019))
 row=np.clip((YTOP-Y)/scale+181,181,687)
 # Smooth wide-field optical/brow/forehead support, central posterior untouched.
 zz=np.clip((z-.020)/.062,0,1);zz=zz*zz*(3-2*zz)
 # Broader at skull, anatomically localized below eyes.
 sig=np.where(row<430,.075,.045)
 Z+=frontdepth(row)*zz*np.exp(-(x/sig)**4)
 backw=np.clip((.033-z)/.068,0,1);backw=backw*backw*(3-2*backw)
 Z+=backdepth(row)*backw
 # Source neutral mouth finishes slightly downturned instead of donor smile.
 Y-=.0014*np.exp(-((y-1.207)/.009)**2)*np.exp(-((z-.086)/.022)**2)*(1-np.exp(-(x/.011)**2))
 # Actual source vs V3 front jaw at f240 y590: half-width 54.55 vs 59.19mm; local lower cheek only.
 jaw=np.exp(-((row-590)/47)**2)*np.clip((Z+.026)/.063,0,1)
 X*=1-.10*jaw
 # f330 actual sagittal nose at y545 V3 +5.1mm; nasal apex lower (~5px) and reduce sharp shelf,
 # broad source-supported muzzle depression near y580–585 true +2.5 to +3.6mm excess.
 nose2=np.exp(-((row-545)/25)**2-(x/.019)**2)*front
 Y-=.0021*nose2
 Z-=.0035*np.exp(-((row-545)/19)**2-(x/.022)**2)*front
 Z-=.0027*np.exp(-((row-584)/27)**2-(x/.044)**2)*front
 # Mature almond aperture orientation; shared ocular shape transform affects carrier and native optics together.
 eye=np.exp(-((np.abs(x)-.043)/.039)**4-((y-1.259)/.029)**4)*front
 Y+=eye*(-.10*(Y-1.525)+.048*(np.abs(X)-.039))
 out=np.c_[X,Y,Z]
 return out
# Ear root is not a decorative blob: independently adjust whole real native ear, preserve shape and root proximity.
# Use same F then smaller ear span and modest lower y; tie medial root to its original transformed position.
def ear_transform(p,sgn):
 q=transform(p);root=transform(np.array([[sgn*.06959,1.253,.019]]))[0]
 q[:,0]=root[0]+.73*(q[:,0]-root[0]);q[:,1]=root[1]+.78*(q[:,1]-root[1])-.006
 q[:,2]=root[2]+.88*(q[:,2]-root[2]);return q
# Full native atlas CC0. Identity-specific palette transformation; preserve original UVs, alpha and details.
a=np.array(Image.open(D/'stage/atlas-original.png').convert('RGBA'))
rgb=a[:,:,:3];Hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
h,s,v=Hsv.transpose(2,0,1);out=a.copy()
# Skin masks from actual selected component texture bounds, remove strongly painted rear shading but retain subtle linework.
def rect_uv(lo,hi):
 x0=int(lo[0]*a.shape[1]);x1=int(np.ceil(hi[0]*a.shape[1]));y0=int((1-hi[1])*a.shape[0]);y1=int(np.ceil((1-lo[1])*a.shape[0]));return np.s_[max(0,y0):min(a.shape[0],y1),max(0,x0):min(a.shape[1],x1)]
for i in [0,2,3]:
 uv=g['TU'][own==i];sl=rect_uv(np.maximum(uv.min((0,1))-.003,0),np.minimum(uv.max((0,1))+.003,1));r=rgb[sl].astype(float);light=(r.max(2)>145)&(r[:,:,0]>r[:,:,2]+5)
 # flatten source back paint deliberately, but retain natural ear relief and actual lips.
 blend=.035 if i==0 else .34;target=np.array([249,218,201]);n=target*(1-blend)+r*blend
 out[sl][:,:,:3]=np.where(light[:,:,None],np.clip(n,0,255),r).astype(np.uint8)
# Recolor the visible blue ocular optical/upper lash texture regions only.
for i in [8,9,13,14,17,18]:
 uv=g['TU'][own==i];sl=rect_uv(np.maximum(uv.min((0,1))-.003,0),np.minimum(uv.max((0,1))+.003,1))
 old=out[sl,:,:3] if False else out[sl][:,:,:3].copy();hsv=cv2.cvtColor(old,cv2.COLOR_RGB2HSV);sat=hsv[:,:,1].astype(float);value=hsv[:,:,2].astype(float)
 col=(sat>42)&((hsv[:,:,0]<35)|(hsv[:,:,0]>160))
 hsv[:,:,0]=np.where(col,109,hsv[:,:,0])
 hsv[:,:,1]=np.where(col,np.where(value<95,np.clip(sat*.2+8,0,120),np.clip(sat*.73+5,0,245)),hsv[:,:,1])
 hsv[:,:,2]=np.where(col,np.where(value<95,value*.85+7,np.minimum(255,value*.98+30)),hsv[:,:,2])
 converted=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
 if i in (8,9):
  # Source actual lash is charcoal, not blue. Sclera whites remain exact color family; only saturated red native lash color re-pigmented.
  pigment=np.stack([.20*value+11,.20*value+10,.23*value+13],-1)
  converted=np.where(col[:,:,None],np.clip(pigment,0,255),old).astype(np.uint8)
 out[sl][:,:,:3]=converted
im=Image.fromarray(out).resize((2048,2048),Image.Resampling.LANCZOS);im.save(D/'stage/pilot-head-albedo.png',optimize=True)
# Select actual anatomically supported neutral-visible source domains; omit hidden alternate panels and extra brows/blush.
# Physical teeth/tongue/cavity: native main carrier has mouth cavity integrated; separate actual 192T and52T components selected.
selected={0:'Head · native CC0 shared skin carrier',2:'Ear.L · native shell',3:'Ear.R · native shell',5:'Oral · tongue/lower inner module',8:'Optic.L · sclera/upper lash carrier',9:'Optic.R · sclera/upper lash carrier',13:'Optic.L · blue iris',14:'Optic.R · blue iris',17:'Optic.L · original highlight',18:'Optic.R · original highlight',31:'Oral · upper inner module',52:'Nose · source detail'}
# Source neutral visible source 34/35 high brows and 47/48 additional lower original eyelid arc are omitted.
# Fresh source-specific brows are placed on actual true skin front chart.
morph_names={'Blink':'EYE_close','MouthOpen':'A','BlinkLeft':'EYE_close.L','BlinkRight':'EYE_close.R'}
meshes=[];TP=transform(P);maps={}
for i,name in selected.items():
 ix=np.flatnonzero(own==i);tris=T[ix];vertices=np.unique(tris);fn=transform if i not in [2,3] else lambda p,s=1 if i==2 else -1:ear_transform(p,s)
 pp=fn(P[vertices]);maps[i]=(vertices,pp)
 # Actual per-corner source UV and normals. Collapse identical tuples only, not semantic seams.
 U=g['TU'][ix].reshape(-1,2);N=g['TN'][ix].reshape(-1,3);indices=tris.ravel()
 eps=1e-6;rawP=P[indices];p1=fn(rawP);J=np.stack([(fn(rawP+np.eye(3)[k]*eps)-fn(rawP-np.eye(3)[k]*eps))/(2*eps) for k in range(3)],2)
 NN=np.linalg.solve(np.swapaxes(J,1,2),N[...,None])[...,0];NN/=np.maximum(np.linalg.norm(NN,axis=1,keepdims=True),1e-12)
 # keys: source raw vertex id + exact original UV/normals; all original per-face physical triangles preserved.
 key=np.c_[indices,np.round(U,7),np.round(N,6)];_,first,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True);orig=indices[first];p1=p1[first];U=U[first];NN=NN[first];F=inverse.reshape(-1,3)
 # Preserve donor native source deformation deltas by applying same map to source deformed points.
 mor={}
 for key0,source in morph_names.items():
  dd=fn(P[orig]+g['shapes'][source][orig])-p1
  if np.linalg.norm(dd,axis=1).max()>1e-8:mor[key0]=dd.astype(np.float32).tolist()
 # Map exact native source joint influences to new role rig semantic ownership, eyes fixed to head in this checkpoint.
 # Native neck weights preserved and normalized across only selected original Neck/Head, Eye.L/R map to Head.
 w=np.zeros((len(P),2))
 for n,idx,weight in g['skin']:w[idx,0 if n=='Neck' else 1]+=weight
 W=w[orig];W/=np.maximum(W.sum(1,keepdims=True),1e-12)
 if not np.all(W.sum(1)>.999): W[W.sum(1)<.999]=[0,1]
 meshes.append(dict(name=name,component=i,P=p1.tolist(),N=NN.tolist(),UV=U.tolist(),I=F.tolist(),C=np.ones((len(first),3)).tolist(),jointNames=['neck_01','Head'],JW=W.tolist(),morph=mor,material='HeadAtlas',metadata=dict(nativeT=len(ix),nativeRawV=len(vertices),nativeShapeNames=morph_names)))
# Exact native 28-edge boundary in source P/I, ordered from directed skin halfedges.
edges=collections.defaultdict(list)
for tri in skinT:
 for a0,b0 in zip(tri,np.roll(tri,-1)):edges[tuple(sorted((int(a0),int(b0))))].append((int(a0),int(b0)))
bd=[r[0] for r in edges.values()if len(r)==1];assert len(bd)==28
nxt=dict(bd);rim=[bd[0][0]]
for _ in range(27):rim.append(nxt[rim[-1]])
assert nxt[rim[-1]]==rim[0]
base=transform(P[rim]);center=base.mean(0);ang=np.arctan2(base[:,0],base[:,2]-center[2]);row=[];r0=base.copy()
# End overlaps below actual dark collar, same neck/head weight function and material. This is not claiming whole-body weld.
r1=np.c_[.030*np.sin(ang),np.full(28,1.442),-.009+.032*np.cos(ang)]
r2=np.c_[.034*np.sin(ang),np.full(28,1.425),-.010+.036*np.cos(ang)]
r3=np.c_[.037*np.sin(ang),np.full(28,1.413),-.012+.038*np.cos(ang)]
PP=np.vstack([r0,.55*r0+.45*r1,r1,r2,r3]);FF=[]
for j in range(4):
 for k0 in range(28):
  k1=(k0+1)%28;a=j*28+k0;b=j*28+k1;c=(j+1)*28+k0;d=(j+1)*28+k1
  # upper boundary follows opposite directed halfedge from source skin.
  FF.extend([[b,a,c],[b,c,d]])
FF=np.asarray(FF);nn=np.zeros_like(PP);cross=np.cross(PP[FF[:,1]]-PP[FF[:,0]],PP[FF[:,2]]-PP[FF[:,0]])
for k in range(3):np.add.at(nn,FF[:,k],cross)
nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-12)
ww=np.c_[np.repeat([.25,.50,.80,1.,1.],28),np.repeat([.75,.50,.20,0.,0.],28)]
# Source native rim actual joint weights, copy exact first ring across separate material seam.
original=np.zeros((len(P),2))
for n,idx,weight in g['skin']:original[idx,0 if n=='Neck' else 1]+=weight
ww[:28]=original[rim]/np.maximum(original[rim].sum(1,keepdims=True),1e-12)
morph={}
for key0,source in morph_names.items():
 dd=transform(P[rim]+g['shapes'][source][rim])-base
 if np.max(np.linalg.norm(dd,axis=1))>1e-9:morph[key0]=np.vstack([dd,.55*dd,np.zeros((84,3))]).tolist()
# Use source-atlas constant flesh UV (main skin top center), all triangles actual 3D.
uv=np.tile([.25,.89],(len(PP),1))
meshes.append(dict(name='Neck · ordered native 28-rim continuation',P=PP.tolist(),N=nn.tolist(),UV=uv.tolist(),I=FF.tolist(),C=np.ones((len(PP),3)).tolist(),jointNames=['neck_01','Head'],JW=ww.tolist(),morph=morph,material='HeadAtlas',metadata={'sharedNativeRim':28,'seamP':'exact upper native geometry','overlapBelowCollar':True}))
# Fresh brow strokes from exact source front trace map (not donor alternative brows), solid thin band aligned to true skin.
# projected XY barycentric ray into actual transformed source skin facets.
q=TP[skinT];xy=q[:,:,:2];den=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,1,1]-xy[:,0,1])*(xy[:,2,0]-xy[:,0,0])
def z_at(points):
 out=[]
 for a in points:
  u=xy[:,1]-xy[:,0];v=xy[:,2]-xy[:,0];dx=a-xy[:,0]
  s=np.divide(dx[:,0]*v[:,1]-dx[:,1]*v[:,0],den,out=np.zeros_like(den),where=abs(den)>1e-14);t=np.divide(u[:,0]*dx[:,1]-u[:,1]*dx[:,0],den,out=np.zeros_like(den),where=abs(den)>1e-14)
  good=(abs(den)>1e-14)&(s>=-1e-8)&(t>=-1e-8)&(s+t<=1+1e-8)
  assert good.any(),a
  out.append(np.max(((1-s-t)*q[:,0,2]+s*q[:,1,2]+t*q[:,2,2])[good]))
 return np.array(out)
def brow(s):
 pts=np.array([[228,436],[244,433],[262,433],[279,435],[296,438],[318,446]])
 if s>0:pts[:,0]=720-pts[:,0]
 p=(pts-np.array([360,181]))*np.array([scale,-scale])+[0,YTOP]
 t=np.linspace(0,1,len(p));u=np.linspace(0,1,14);center=np.stack([PchipInterpolator(t,p[:,k])(u)for k in range(2)],1)
 width=np.interp(u,[0,.2,.52,.85,1],[.0002,.0017,.0025,.0022,.00015])
 pts2=np.stack([center+[0,1]*width[:,None]/2,center-[0,1]*width[:,None]/2],1).reshape(-1,2);p3=np.c_[pts2,z_at(pts2)+.0006];F=[]
 for i in range(len(u)-1):
  a=2*i;F.extend([[a,a+1,a+2],[a+1,a+3,a+2]])
 F=np.array(F);fn=np.cross(p3[F[:,1]]-p3[F[:,0]],p3[F[:,2]]-p3[F[:,0]])
 if fn[:,2].mean()<0:F=F[:,::-1]
 color=np.array([.048,.042,.046]);meshes.append(dict(name='Eyebrow.'+('L'if s>0 else'R')+' · actual reference stroke',P=p3.tolist(),N=np.tile([0,0,1.],(len(p3),1)).tolist(),UV=np.c_[np.repeat(u,2),np.tile([0,1],len(u))].tolist(),I=F.tolist(),C=np.tile(color,(len(p3),1)).tolist(),jointNames=['Head'],JW=np.ones((len(p3),1)).tolist(),morph={},material='Ink'))
brow(-1);brow(1)
receipt={'sourceSHA':sha(raw),'nativeCarrierTriangles':len(skinT),'selectedComponents':selected,'sourceAtlasSHA':sha((D/'stage/atlas-original.png').read_bytes()),'adaptedAtlasSHA':sha((D/'stage/pilot-head-albedo.png').read_bytes()),'sourceFrontReg':{'frame':240,'centerX':360,'crownY':181,'chinY':687,'H_m':H,'Ytop':YTOP,'scale_m_per_pixel':scale},'sideFrames':[330,420],'nativeVerticalStations':ys.tolist(),'targetVerticalStations':yt.tolist(),'artCorrectionScope':'V3 true f240 jaw half width 54.55 vs 59.19mm at y590; f330 nose 545 excess5.14mm; muzzle585 excess3.6mm; local smooth semantic fields and source lash charcoal, not whole silhouette fit','profileCorrectionFront_mm':depth_rows.tolist(),'profileCorrectionRear_mm':back_rows.tolist(),'nativeWidthStation':samples.tolist(),'widthFactors':list(map(float,sx)),'targetTriangles':sum(len(x['I'])for x in meshes),'timingSecs':time.monotonic()-START,'limitations':['source angles approximate','source native carrier has pre-existing self contacts','eyes use actual native aperture/optical layers, not an invented closed globe; native shader not claimed','original source shape morphs only four named controls in this checkpoint, Eye joint mapped Head']}
(D/'stage/head.json').write_text(json.dumps(dict(meshes=meshes,receipt=receipt),separators=(',',':')));(D/'stage/head-receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
