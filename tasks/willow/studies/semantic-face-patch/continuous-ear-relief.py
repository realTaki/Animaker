#!/usr/bin/env python3
"""One coherent actual ear shell relief reconstruction, isolated from jaw.
Original root, backside and true outer perimeter exact; keep 217V/396T per
ear. Re-shape only three interior semantic rings into outer helix, open
scapha groove and a shifted kidney-like antihelix/concha, with continuous
connected physical surfaces. Source visible C-curve and concha guide are
observed image cues, not falsely exact mirrored 3D matches. Existing fixed
color stays unchanged; physical clay separately reveals actual relief.
"""
import os
from pathlib import Path
from collections import defaultdict
import struct,copy,json,hashlib,sys,ast
import numpy as np
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')))
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
S=.414/350;src='continuous-broad-orbit-full';stem='continuous-ear-relief'
raw=(D/(src+'.glb')).read_bytes();old=json.loads((D/(src+'-mesh.json')).read_text());new=copy.deepcopy(old)
tree=ast.parse(Path(__file__).with_name('continuous-jaw-meridians.py').read_text())
for name in ('norm','weld','edges','facet','parse'):
 f=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name);exec(compile(ast.Module(body=[f],type_ignores=[]),'<existing actual geometry tools>','exec'),globals())
def smooth(x):
 x=np.clip(x,0,1);return x*x*x*(10-15*x+6*x*x)
# Explicit sparse source-visible line identity read from historical source.
# Independent opposite-side estimates disagree (ear is AI source). No
# exact shared depth target: only consistent anatomical C-shape structure.
guide={'upperAntihelixApex':{0:(232,196),50:(204,193),80:(137,192),190:(124,191),210:(77,193)},
'frontTragusJoin':{0:(221,207),50:(190,205),80:(128,205),190:(138,205),210:(88,205)},
'conchaUpperPosterior':{0:(228,210),50:(202,210),80:(137,207),190:(130,207),210:(81,208)},
'conchaLowerAnterior':{0:(216,230),50:(185,228),80:(125,225),190:(139,225),210:(93,226)}}
cam=json.loads((D/'continuous-base-source-observations.json').read_text())['camera'];ambiguity={}
for name,pts in guide.items():
 rr=[]
 for fs in [(50,80),(190,210)]:
  A=[];b=[]
  for f in fs:
   a=np.deg2rad(cam[str(f)]['yaw']);side=1 if f<140 else -1;A.append([side*np.cos(a),-np.sin(a)]);b.append(pts[f][0]-140-cam[str(f)]['shiftX'])
  rr.append(np.linalg.lstsq(np.asarray(A),b,rcond=None)[0].tolist())
 ambiguity[name]={'eachSideEstimatedXabsZPx':rr,'sourceYRangePx':[min(q[1]for q in pts.values()),max(q[1]for q in pts.values())]}
C=np.array([-7.,209.]);reports=[]
for k,side in [(7,1),(8,-1)]:
 p=old[k];P=np.asarray(p['P'],np.float32).astype(float);F=np.asarray(p['F'],int);N=np.asarray(p['N'],np.float32);n=(len(P)-1)//6;assert n==36 and len(F)==396
 a=P[2*n:3*n];O=np.c_[a[:,2]/S,175-(a[:,1]-1.615)/S];ox=side*a[:,0]/S;d=O-C
 th=np.arctan2(d[:,1]/20,d[:,0]/12);co=np.cos(th);sn=np.sin(th)
 # Top/outer C form intentionally open toward the front/lower lobe.
 # Shape inferred from actual repeated visible source helix/concha line
 # directions, not a direct reproduction of individual uncertain points.
 Ccrest=smooth((.67-co)/1.05)*(1-smooth((sn-.20)/.75))
 tragus=np.exp(-.5*((O[:,1]-204)/7.)**2)*np.maximum(co,0)**3
 # Same real boundary with curved interior three-ring flow. Ear bowl is
 # shifted anterior/downward, giving a kidney-like inner chart, no radial
 # center pretending to be the concha's whole anatomy.
 YZ3=C+.86*d
 YZ4=C+np.array([1.35,1.0])+.70*d
 YZ5=C+np.array([3.0,2.7])+.49*d
 # open anterior portion of the inner antihelix, while lower lobe remains
 # broad and smooth; no coincident thin duplicate mesh or drawn fold.
 YZ5[:,0]-=.8*np.maximum(co,0)*(1-.7*np.maximum(sn,0))
 xc=86.3
 X3=ox+.35*Ccrest
 X4=xc+.35*(ox-xc)-.75*Ccrest+.55*tragus
 X5=xc+.23*(ox-xc)+3.0*Ccrest+1.35*tragus
 def world(yz,x):return np.c_[side*x*S,1.615+(175-yz[:,1])*S,yz[:,0]*S]
 G=P.copy();G[3*n:4*n]=world(YZ3,X3);G[4*n:5*n]=world(YZ4,X4);G[5*n:6*n]=world(YZ5,X5);G[-1]=world(np.array([C+[3.5,3.2]]),np.array([xc]))[0]
 G=G.astype(np.float32).astype(float);assert np.array_equal(G[:3*n],P[:3*n])
 # True physical normal geometry; same shared root normals exact. Do not
 # alter established color or hide geometric fold with custom shader.
 n1=norm(G,F).astype(np.float32);n1[:n]=N[:n]
 # Real same triangle topology and source physical boundary. The actual
 # old/new signed broad face orientation may change on deliberate relief;
 # area and strict crossing gates, not just smooth shading.
 u,l=facet(P,F);v,m=facet(G,F);dot=(u*v).sum(1)
 # Inside ear front-facing chart projected to source side-plane: all three
 # new actual rings from one nested domain; no inversion of triangle side
 # orientation compared to old on the same interior triangles.
 q=G[F];C0=P[F];dyz=np.asarray([[[w[2],-w[1]]for w in t]for t in q]);dyz0=np.asarray([[[w[2],-w[1]]for w in t]for t in C0])
 def signed(t):
  a=t[:,1]-t[:,0];b=t[:,2]-t[:,0];return a[:,0]*b[:,1]-a[:,1]*b[:,0]
 inner=np.all(F>=2*n,axis=1);oldproj=signed(dyz0)[inner];newproj=signed(dyz)[inner]
 flipped=int(((oldproj*newproj)<0).sum());assert flipped==0,('projected inner domain orientation',flipped)
 ss=exact(G,F,np.ones(len(F),bool))
 new[k]['P']=G.tolist();new[k]['N']=n1.tolist()
 reports.append({'side':side,'rootVExact':n,'rootBackOuterVExact':3*n,'actualV':len(G),'actualT':len(F),'PChanged':int(np.any(G!=P,axis=1).sum()),'minimumAreaRatio':float((m/l).min()),'minimumPhysicalFacetDot':float(dot.min()),'minimumActualArea':float(m.min()/2),'sameSideProjectedInnerFacetOrientation':flipped==0,'strictOwnPairs':ss.tolist(),'maximumMoveMm':float(np.linalg.norm(G-P,axis=1).max()*1000),'outerHelixActualLateralPxMinMax':[float(X3.min()),float(X3.max())],'scaphaGrooveActualLateralPxMinMax':[float(X4.min()),float(X4.max())],'innerAntihelixActualLateralPxMinMax':[float(X5.min()),float(X5.max())]})
A,I=weld(new[:11]);B,J=weld(new);A0,I0=weld(old[:11]);assert np.array_equal(I,I0)
st=exact(A,I,np.ones(len(I),bool));sta=exact(B,J,np.ones(len(J),bool));e=edges(I);bad=sum(len(t)>2 or(len(t)==2 and t[0][1:]!=t[1][1:][::-1])for t in e.values());bd=sum(len(t)==1 for t in e.values())
r={'scope':'Original attached physical pinna sculpture: one source-visible C-shape structural relief proposal, no exact symmetric source depth, same overall pre-existing root/back/outer rim geometry and prior full head. No material or jaw work, no extra faces, same exact P/I outside both pinnae. Clay and actual visual support separately assessed.',
'parentGlbSha256':hashlib.sha256(raw).hexdigest(),'sourceImageSparseCueSideAmbiguity':ambiguity,'earActual':reports,'allNonEarPartsExact':all(new[i]==old[i]for i in range(15)if i not in (7,8)),'actualPhysicalWeldedV':len(A),'actualPhysicalT':len(I),'neckBoundary':bd,'badEdges':bad,'strictPhysicalPairs':st.tolist(),'strictIncludingPigmentPairs':sta.tolist()}
(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(stem+'-mesh.json')).write_text(json.dumps(new,indent=2)+'\n');print(r)
assert not len(st)and not len(sta)and bad==0 and bd==30 and all(q['minimumAreaRatio']>.1 and not q['strictOwnPairs']for q in reports)
g,buf=parse(raw);buf=bytearray(buf)
for k in (7,8):
 pr=g['meshes'][k]['primitives'][0]
 for sem,key in [('POSITION','P'),('NORMAL','N')]:
  ai=pr['attributes'][sem];ac=g['accessors'][ai];vw=g['bufferViews'][ac['bufferView']];v=np.ndarray((ac['count'],3),dtype='<f4',buffer=buf,offset=vw.get('byteOffset',0)+ac.get('byteOffset',0),strides=(vw.get('byteStride',12),4));assert np.array_equal(v,np.asarray(old[k][key],np.float32));U=np.asarray(new[k][key],np.float32);v[:]=U
  if 'min'in ac:ac['min']=U.min(0).tolist()
  if 'max'in ac:ac['max']=U.max(0).tolist()
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
blob=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(stem+'.glb')).write_bytes(blob);r['actualGlbSha256']=hashlib.sha256(blob).hexdigest();(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print('actual',r['actualGlbSha256'])
