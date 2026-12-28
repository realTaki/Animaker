from pathlib import Path
import numpy as np,json,hashlib,math
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from inspect_vrm import extract,read_glb,accessor
from collections import Counter,defaultdict
PTH=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
S=320
def compact(P,I):
 k=np.unique(I);mp=np.full(len(P),-1);mp[k]=np.arange(len(k));return P[k],mp[I],k
def metrics(P,I,nativeloop=True):
 P,I,k=compact(np.asarray(P),np.asarray(I))
 # exact source coordinate weld; no repair of connectivity, source seam diagnostic only
 Q,W=np.unique(P,axis=0,return_inverse=True);F=W[I]
 e=np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1)
 E,C=np.unique(e,axis=0,return_counts=True)
 ar=np.linalg.norm(np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]),axis=1)/2
 n,L=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(Q),len(Q))),directed=False)
 B=E[C==1];L0=[]
 if len(B):
  Bv,Bi=np.unique(B,return_inverse=True);Ba=Bi.reshape(-1,2)
  nB,LB=connected_components(coo_matrix((np.ones(len(Ba)),(Ba[:,0],Ba[:,1])),shape=(len(Bv),len(Bv))),directed=False)
  deg=np.bincount(Ba.ravel(),minlength=len(Bv))
  for j in range(nB):
   sel=LB==j; ids=Bv[sel]; xyz=Q[ids]
   L0.append(dict(vertices=int(sel.sum()),closed_cycle=bool(np.all(deg[sel]==2)),edges=int((LB[Ba[:,0]]==j).sum()),extent_over_component_height=np.round(np.ptp(xyz,axis=0)/max(np.ptp(Q[:,1]),1e-12),5).tolist(),center_height_fraction=float((xyz[:,1].mean()-Q[:,1].min())/max(np.ptp(Q[:,1]),1e-12)),center_abs_x_over_width=float(abs(xyz[:,0].mean()-np.mean([Q[:,0].min(),Q[:,0].max()]))/max(np.ptp(Q[:,0]),1e-12))))
 comps=sorted([(int(sum(L[F[:,0]]==i)),int(sum(L==i))) for i in range(n)],reverse=True)
 return dict(refV=len(P),weldV=len(Q),T=len(I),degenerate_index_or_zero_area=int(np.sum((F[:,0]==F[:,1])|(F[:,1]==F[:,2])|(F[:,0]==F[:,2])|(ar<=1e-18))),boundary_edges=int(len(B)),boundary_cycles=L0,nonmanifold_gt2=int(np.sum(C>2)),components_T_V=comps,chi=int(len(Q)-len(E)+len(F)))
def normalize(v):
 return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-20)
def draw(parts,yaw,center,height,wire=False):
 theta=math.radians(yaw);r=np.array([math.cos(theta),0,-math.sin(theta)]);u=np.array([0,1,0]);v=np.array([math.sin(theta),0,math.cos(theta)])
 scale=265/height;zbuf=np.full((S,S),-np.inf);rgb=np.full((S,S,3),[47,53,64],dtype=np.uint8); L=normalize(np.array([-.35,.66,1.0]))
 for q in parts:
  P=q['P'];I=q['I'];N=q['N']
  A=np.c_[(P-center)@r*scale+S/2,S/2-(P-center)@u*scale,(P-center)@v]
  edge_set=q.get('polygon_edges')
  col=np.array(q['color'],float)
  for ix in I:
   t=A[ix]; e=t[1,:2]-t[0,:2]; f=t[2,:2]-t[0,:2]; den=e[0]*f[1]-e[1]*f[0]
   # shaded source primitive material geometry with conventional front-face culling;
   # authored Godette sheets and VRoid double-sided materials are rendered two-sided.
   if abs(den)<1e-12 or (den>0 and not q.get('two_sided',False)):continue
   x0=max(0,int(np.floor(t[:,0].min())));x1=min(S-1,int(np.ceil(t[:,0].max())))
   y0=max(0,int(np.floor(t[:,1].min())));y1=min(S-1,int(np.ceil(t[:,1].max())))
   if x1<x0 or y1<y0:continue
   yy,xx=np.mgrid[y0:y1+1,x0:x1+1];dx=xx+.5-t[0,0];dy=yy+.5-t[0,1]
   b=(dx*f[1]-dy*f[0])/den;c=(e[0]*dy-e[1]*dx)/den;a=1-b-c
   z=a*t[0,2]+b*t[1,2]+c*t[2,2]
   zz=zbuf[y0:y1+1,x0:x1+1]
   hit=(a>=-1e-8)&(b>=-1e-8)&(c>=-1e-8)&(z>zz)
   if not hit.any():continue
   if N is not None: nn=normalize(a[...,None]*N[ix[0]]+b[...,None]*N[ix[1]]+c[...,None]*N[ix[2]])
   else:nn=normalize(np.cross(P[ix[1]]-P[ix[0]],P[ix[2]]-P[ix[0]]))[None,None,:]
   # Keep source normal orientation; back-facing two-sided card reverses for this gray study.
   if den>0:nn=-nn
   light=np.clip(nn@L,0,1);shade=.49+.51*light
   C=np.broadcast_to(np.round(shade[...,None]*col).astype(np.uint8),(*z.shape,3)).copy()
   if wire:
    alt=[abs(den)/max(np.linalg.norm(t[1,:2]-t[2,:2]),1e-10),abs(den)/max(np.linalg.norm(t[2,:2]-t[0,:2]),1e-10),abs(den)/max(np.linalg.norm(t[0,:2]-t[1,:2]),1e-10)]
    dists=np.stack([a*alt[0],b*alt[1],c*alt[2]])
    if edge_set is not None:
     for j in range(3):
      if tuple(sorted([int(ix[(j+1)%3]),int(ix[(j+2)%3])])) not in edge_set:dists[j]=np.inf
    line=np.min(dists,axis=0)<.65
    C[line]=[48,52,60]
   zz[hit]=z[hit];rgb[y0:y1+1,x0:x1+1][hit]=C[hit]
 return Image.fromarray(rgb)
def face_vrm(path):
 g,b=read_glb(path)
 arr,r=extract(path);a=[q for q in arr if q['node']=='Face']
 # Same POSITION accessor/index domain per primitive; assert actual equality.
 assert len(a)==9 and all(np.array_equal(q['sourceP'],a[0]['sourceP']) for q in a)
 P=a[0]['sourceP'].astype(float);P[:,[0,2]]*=-1
 mats={m['name']:m for m in g['materials']}
 parts=[]; stats={}
 for q in a:
  name=q['material'].split('_')[3] if len(q['material'].split('_'))>3 else q['material']
  name=q['material']; col=(205,205,205)
  if 'EyeWhite' in name:col=(238,238,238)
  elif 'EyeIris' in name:col=(105,105,105)
  elif 'FaceMouth' in name:col=(153,153,153)
  # render original rest via skin (record max difference), rigid coordinate change +180Y to face camera
  pp=q['P'].copy();pp[:,[0,2]]*=-1
  nn=q['N'].copy() if q['N'] is not None else None
  if nn is not None:nn[:,[0,2]]*=-1
  stats[q['id']+':'+name]=metrics(P,q['I'])
  parts.append(dict(P=pp,I=q['I'],N=nn,color=col,two_sided=bool(mats[name].get('doubleSided',False)),name=name))
 skin=[q for q in parts if '_SKIN' in q['name']]
 skI=np.vstack([q['I'] for q in skin]); skP=parts[0]['P'][np.unique(skI)]
 # No texture-dependent glint/ink opacity maps interpreted as physical surfaces.
 matte=[q for q in parts if ('_SKIN' in q['name'] or 'EyeWhite' in q['name'] or 'EyeIris' in q['name'] or 'FaceMouth' in q['name'])]
 rest_center=(skP.min(0)+skP.max(0))/2;H=np.ptp(skP[:,1]);W=np.ptp(skP[:,0]);D=np.ptp(skP[:,2])
 # Read real neutral target names / exact morph availability.
 m=r['meta'];report=dict(sha256=r['sha256'],bytes=path.stat().st_size,format='VRM 0 / binary glTF',author=m['author'],title=m['title'],embeddedLicense=m['licenseName'],rawTotalTriangles=sum(len(q['I']) for q in arr),faceRawAccessorsV=len(a[0]['sourceP']),facePrimitiveT=sum(len(q['I']) for q in a),faceTargetCount=len(a[0]['targetNames']),faceTargetNames=a[0]['targetNames'],facePrimStats=stats,skin=metrics(P,skI),skinHeightM=float(H),skinWidthOverHeight=float(W/H),skinDepthOverHeight=float(D/H),maxFaceNeutralSkinDeltaM=max(q['skinDelta'] for q in a),matteOmitted=['EyeHighlight','FaceBrow','FaceEyelash','FaceEyeline'])
 return parts,skin,matte,rest_center,H,report,a
def face_godette():
 q=json.loads((PTH/'godette-head-private.json').read_text()); parts=[];stats={}
 for a in q:
  P=np.array(a['P']);I=np.array(a['I']);N=np.array(a['N'])
  E={tuple(sorted((i,j))) for f in a['polygons'] for i,j in zip(f,f[1:]+f[:1])}
  col=(205,205,205)
  if a['name']=='eyes':col=(125,125,125)
  if a['name']=='mouth':col=(120,120,120)
  if a['name'] in ('eyelashes','eyebrows'):col=(95,95,95)
  stats[a['name']]={'rawV':a['sourceV'],'rawPolygonsByDegree':a['sourceFaces'],'actualModifiers':a['modifiers'],'evaluatedPolygonDegrees':a['evalFaces'],'evaluatedTriangleStats':metrics(P,I)}
  parts.append(dict(P=P,I=I,N=N,color=col,two_sided=True,name=a['name'],polygon_edges=E))
 skin=[a for a in parts if a['name'] in ('head','ear')];matte=[a for a in parts if a['name']!='Cylinder.002']
 S0=np.concatenate([a['P'] for a in skin]);H=np.ptp(S0[:,1]);C=(S0.min(0)+S0.max(0))/2
 report=dict(sha256=sha(PTH/'godette.blend'),bytes=(PTH/'godette.blend').stat().st_size,format='native Blender 2.79, read in 4.3.2',author='SirRichard94',title='Low-poly Godette',assetLicense='CC BY 3.0 Unported',nativeAndEvaluatedParts=stats,skinHeightBlenderUnits=float(H),skinWidthOverHeight=float(np.ptp(S0[:,0])/H),skinDepthOverHeight=float(np.ptp(S0[:,2])/H),matteOmitted=['hair','earpiece/robot decorative elements','Cylinder.002 neck'],unitScope='Blender source arbitrary scale; height ratios only')
 return parts,skin,matte,C,H,report
R=[];A=[]
for f in ['female.vrm','male.vrm']:
 p,s,m,c,h,r,a=face_vrm(PTH/f);R.append((f,p,s,m,c,h,r));A.append(a)
p,s,m,c,h,r=face_godette();R.append(('godette.blend',p,s,m,c,h,r))
same=[]
for a,b in zip(*A):
 ia=a['I'];ib=b['I']
 same.append(dict(material=a['material'],samePositionAccessorCount=len(a['sourceP'])==len(b['sourceP']),exactIndexArray=bool(np.array_equal(ia,ib)),sameUnorderedIndexTriples=set(map(tuple,np.sort(ia,axis=1)))==set(map(tuple,np.sort(ib,axis=1))),triangleCount=len(ia)))
# Source-authored shared same-index morph topology can be measured directly, without distributing any coordinates.
agg={'method':'Actual source geometry, no source model modification. VRM original raw accessor position weld for incidence; neutral skinned original source for raster, proper +180Y coordinate change. Godette Blender evaluated Mirror/Shrinkwrap before rendering, exact per-part position weld then actual original evaluated polygon edges. All views normalized whole skin height including ears, no per-camera re-framing. No textures; pale skin, gray optics, darker iris; no alpha-dependent highlight/ink carrier in VRoid clay. No meshes or coordinates in aggregate.','sources':{k:r for k,_,_,_,_,_,r in R},'vroidSameFamilyPrimitiveIdentity':same}
(PTH/'head-comparison-aggregate.json').write_text(json.dumps(agg,indent=2,allow_nan=False))
# 4 cameras same 320 square per head, two rows per source
W=4*S;TH=66;HH=3*(2*S+TH)+52
board=Image.new('RGB',(W,HH),(30,36,44));d=ImageDraw.Draw(board)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
try:F=ImageFont.truetype(font,18);T=ImageFont.truetype(font,25)
except:F=T=None
d.text((12,10),'Actual open/permissioned anime head geometry | gray and visible physical topology',font=T,fill='white')
for i,(k,p,s,m,c,h,r) in enumerate(R):
 y=52+i*(2*S+TH);lab='Hinzka / VRoid donor: '+k.split('.')[0] if i<2 else 'SirRichard94 / Godette (CC BY 3.0)'
 txt=lab+(f'  |  actual skin 4,232 triangles | {r["faceTargetCount"]} face morphs' if i<2 else '  |  head 62V / 56 polygons authored half → 104V / 204T evaluated mirror')
 d.text((12,y+4),txt,font=F,fill='white')
 d.text((12,y+32),'Top: gray physical face and optical geometry; bottom: skin-only visible source edges. No textures, common height within each model.',font=F,fill=(215,221,231))
 for j,angle in enumerate([0,45,90,180]):
  for row,qs,wire in [(0,m,False),(1,s,True)]:
   im=draw(qs,angle,c,h,wire);board.paste(im,(j*S,y+TH+row*S))
  d.text((j*S+9,y+TH+5),str(angle)+'°',font=F,fill='white')
board.save(PTH/'actual-open-heads-gray-wire.jpg',quality=88)
print('board',sha(PTH/'actual-open-heads-gray-wire.jpg'),'agg',sha(PTH/'head-comparison-aggregate.json'))
for k,p,s,m,c,h,r in R:
 print(k,'skin ratios',r['skinWidthOverHeight'],r['skinDepthOverHeight'])
 if 'skin' in r:print('skin',r['skin'])
 else:print('head',r['nativeAndEvaluatedParts']['head'])
print('same index',same)
