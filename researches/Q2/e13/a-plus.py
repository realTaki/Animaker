"""Retrofitted competent historical A+: preserve original head, eye, hair,
body and native morphs; replace old opaque oral cap by same real oral
chamber/detail technique, shared actual original inner mouth boundary."""
from pathlib import Path
import os,json,hashlib
import numpy as np
from glb_io import GLB
from anatomy import boundary,oral_modules,ring_bridge
from pack import lin,normals,unit,A
D=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
g=GLB(A);assert sha(A)=='bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2'
pr=g.prim(64);P=g.arr(pr['attributes']['POSITION']).astype(float);F=g.faces(64);bad,loops=boundary(F);assert not bad
mouth=next(x[::-1]for x in loops if .10<P[x,1].mean()<.17 and len(x)==32)
neutral=P[mouth];theta=None
def oral(rim,q,theta=None):
 arr,dent,theta=oral_modules(rim,q,theta)
 P0=np.vstack([rim,*arr]);N=len(rim);ix=np.arange(N);r1=np.arange(N,2*N);r2=np.arange(2*N,3*N);r3=np.arange(3*N,4*N);pole=4*N
 f1=ring_bridge(ix,r1);f2=np.vstack([ring_bridge(r1,r2),ring_bridge(r2,r3),[[r3[i],r3[(i+1)%N],pole]for i in range(N)]])
 return [(P0,f1),(P0,f2),*dent],theta
base,theta=oral(neutral,0);M=[]
for k in range(4):
 pose=P+g.arr(pr['targets'][k]['POSITION']).astype(float)
 out,_=oral(pose[mouth],0 if k<2 else .5 if k==2 else 1,theta);M.append(out)
def put(v,kind,component=5126,target=None):
 d={5126:'<f4',5125:'<u4'}[component];a=np.ascontiguousarray(v,dtype=d);g.b.extend(b'\0'*(-len(g.b)%4));off=len(g.b);g.b.extend(a.tobytes());bv={'buffer':0,'byteOffset':off,'byteLength':a.nbytes}
 if target:bv['target']=target
 g.j['bufferViews'].append(bv);n=a.reshape(len(a),-1);q={'bufferView':len(g.j['bufferViews'])-1,'componentType':component,'count':len(a),'type':kind,'min':n.min(0).tolist(),'max':n.max(0).tolist()};g.j['accessors'].append(q);return len(g.j['accessors'])-1
parent=g.parent[66];g.j['nodes'][parent]['children'].remove(66)
new=[]
for j,(name,c)in enumerate([('Aplus_mouth_lip_wall',[154,78,81]),('Aplus_recessed_oral_cavity',[71,31,43]),('Aplus_upper_teeth',[244,230,216]),('Aplus_lower_teeth',[244,230,216]),('Aplus_tongue',[188,86,111])]):
 p,f=base[j];ids=np.unique(f);rem=np.full(len(p),-1,int);rem[ids]=np.arange(len(ids));ix=rem[f];p=p[ids];N=normals(p,ix)
 mat=len(g.j['materials']);g.j['materials'].append({'name':name,'pbrMetallicRoughness':{'baseColorFactor':[*lin(c).tolist(),1.],'roughnessFactor':.9,'metallicFactor':0}})
 a0={'POSITION':put(p,'VEC3',target=34962),'NORMAL':put(N,'VEC3',target=34962)}
 tg=[]
 for z in M:
  q=z[j][0][ids];nn=normals(q,ix);tg.append({'POSITION':put(q-p,'VEC3',target=34962),'NORMAL':put(nn-N,'VEC3',target=34962)})
 mesh={'name':name,'primitives':[{'attributes':a0,'indices':put(ix.ravel(),'SCALAR',5125,34963),'mode':4,'material':mat,'targets':tg}],'weights':[0.]*4,'extras':{'targetNames':['blinkHalf','blinkNear','mouthSmall','mouthWide']}}
 i=len(g.j['nodes']);g.j['nodes'].append({'name':name,'mesh':len(g.j['meshes'])});g.j['meshes'].append(mesh);g.j['nodes'][parent]['children'].append(i);new.append(i)
for a in g.j['animations']:
 head=next(q for q in a['channels']if q['target']['node']==64);a['channels']=[q for q in a['channels']if q['target']['node']!=66]
 for i in new:a['channels'].append({'sampler':head['sampler'],'target':{'node':i,'path':'weights'}})
g.write(D/'Aplus.glb')
(D/'Aplus-receipt.json').write_text(json.dumps({'actualSha256':sha(D/'Aplus.glb'),'historicalOriginalSha256':sha(A),'oldOralCapNodeRemovedFromScene':66,'actualNewAnatomyNodes':new,'unchangedOriginalHeadPIMorphs':True,'actualMouthRim':mouth.tolist(),'newTriangles':[len(x[1])for x in base],'sameOriginalClipTiming':True,'scope':'Competent historical A+ retains original authored head, eye, ears, hair and other region data, removes only old opaque mouth cap from scene; same real independent mouth/teeth/tongue scoped retrofit.'},indent=2)+'\n')
print('A+',sha(D/'Aplus.glb'),'new ',new)
