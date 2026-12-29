"""Independent standard binary readback (native P/I/UV/J/W, actual posed meshes and selected strict contact)."""
import sys,json,time,hashlib,collections
from pathlib import Path
import numpy as np
D=Path(__file__).parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import exact,cross_exact
path=Path(sys.argv[2]);out=Path(sys.argv[3]);T0=time.monotonic();g=PosedGLB(path);ge=[];parts=g.parts()
def group(n):
 if n.startswith('Hair.'):return 'hair'
 if n.startswith(('Head','Ear','Neck','Nose')):return 'head'
 if n.startswith(('Optic','Eyebrow')):return 'eyes'
 if n.startswith('Oral'):return 'oral'
 if n.startswith('Glove'):return 'glove'
 if n.startswith('Body'):return 'body'
 return 'garment'
def wmesh(p,f):
 wp,iv=np.unique(p.astype(np.float32),axis=0,return_inverse=True);return wp.astype(float),iv.reshape(-1)[f]
for (j,_,name,p),q in zip(g.surfaces(),parts):
 a=p['attributes'];P=g.array(a['POSITION']).astype(float);F=q.triangles;N=g.array(a['NORMAL']).astype(float);UV=g.array(a['TEXCOORD_0']);W=g.array(a['WEIGHTS_0']);J=g.array(a['JOINTS_0'])
 assert all(np.isfinite(x).all()for x in [P,N,UV,W])and np.min(F)>=0 and np.max(F)<len(P) and int(J.max())<len(g.doc['skins'][0]['joints'])
 wp,wf=wmesh(P,F);edges=collections.defaultdict(list)
 for f in wf:
  for a0,b0 in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a0),int(b0))))].append((int(a0),int(b0)))
 nonman=sum(len(v)>2 for v in edges.values());wind=sum(len(v)==2 and v[0]==v[1]for v in edges.values());bd=sum(len(v)==1 for v in edges.values())
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 rec={'name':name,'group':group(name),'T':len(F),'rawV':len(P),'weldedV':len(wp),'boundaryEdges':bd,'nonmanifold':nonman,'sameDirectedEdges':wind,'degenerateAt1e-12':int((area<=1e-12).sum()),'normalZeroOrShort':int((np.linalg.norm(N,axis=1)<.9).sum()),'weightError':float(np.max(abs(W.sum(1)-1))),'bindMaxM':float(np.linalg.norm(q.points-P,axis=1).max()),'morphs':g.doc['meshes'][g.nodes[j]['mesh']].get('extras',{}).get('targetNames',[])}
 if len(F) and rec['group'] in {'hair','head','eyes','oral','glove','body'}:
  pair=exact(wp,wf,np.ones(len(wf),bool));rec['strictSelf']=len(pair);rec['selfWitness']=pair[:3].tolist()
 else:rec['strictSelf']=None
 ge.append(rec)
 print(rec['name'],rec['T'],bd,nonman,wind,rec['strictSelf'],flush=True)
def inter(a,b,same=False):
 # physical group joined; direct exact chosen pairs after bounding.
 pa,fa,oa=join(a);pb,fb,ob=join(b)
 if same:
  pp=np.vstack([x.points for x in a]);P,F,O=join(a)
  pairs=exact(P.astype(float),F,np.ones(len(F),bool));pairs=pairs[O[pairs[:,0]]!=O[pairs[:,1]]];owner=collections.Counter((a[int(O[i])].name,a[int(O[j])].name)for i,j in pairs)
  xyz=(P[F[pairs[:,0]]].mean(1)+P[F[pairs[:,1]]].mean(1))/2
  return {'total':len(pairs),'rootYge1.58':int((xyz[:,1]>=1.58).sum()),'namedPairs':[{'a':x,'b':y,'count':n}for (x,y),n in owner.most_common()],'witness':{'pairs':pairs[:10].tolist(),'xyz':xyz[:10].tolist()}}
 # Restrict non-overlapping major triangle groups from B via AABB, no omission inside intersecting AABBs.
 lo=pa.min(0);hi=pa.max(0);nb=pb[fb];keep=(nb.max(1)>=lo).all(1)&(nb.min(1)<=hi).all(1)
 if not keep.any():return {'total':0,'rootYge1.58':0,'namedPairs':[],'witness':{}}
 q=cross_exact(pa.astype(float),fa,pb.astype(float),fb,selected_b=keep)
 owner=collections.Counter((a[int(oa[i])].name,b[int(ob[j])].name)for i,j in q)
 xyz=(pa[fa[q[:,0]]].mean(1)+pb[fb[q[:,1]]].mean(1))/2
 return {'total':len(q),'rootYge1.58':int((xyz[:,1]>=1.58).sum()),'namedPairs':[{'a':x,'b':y,'count':n}for (x,y),n in owner.most_common()],'witness':{'pairs':q[:10].tolist(),'xyz':xyz[:10].tolist()}}
states=[('Rest',None,0)]+[('Blink'+str(t),'Blink',t)for t in [.25,.5,.75]]+[('Mouth'+str(t),'MouthOpen',t)for t in [.25,.5,.75]]+[('HeadTurn'+str(t),'HeadTurn',t)for t in [.5,1.5]]+[('Motion'+str(t),'NativeMotionStress',t)for t in [.5,1.5]]
pose=[]
for nm,clip,t in states:
 use=parts if clip is None else g.parts(clip=clip,time=t)
 by={k:[p for p in use if group(p.name)==k]for k in ['head','eyes','oral','hair','body','garment','glove']}
 row={'state':nm,'clip':clip,'time':t,'finite':all(np.isfinite(p.points).all()for p in use),'bounds':[np.vstack([p.points for p in use]).min(0).tolist(),np.vstack([p.points for p in use]).max(0).tolist()]}
 # target true physical head/oral morph and hair checks, same semantic categories. Rest garment/body selected contacts, motion only critical selected pairs.
 defs=[('head-eyes',by['head'],by['eyes']),('head-oral',by['head'],by['oral'])]
 if nm=='Rest' or nm.startswith(('HeadTurn','Motion')):
  defs += [('hair-head',by['hair'],by['head']),('hair-hair',by['hair'],by['hair']),('hair-body-garment',by['hair'],by['body']+by['garment']),('glove-garment',by['glove'],by['garment'])]
 for lab,a,b in defs:
  if a and b:row[lab]=inter(a,b,lab=='hair-hair')
 if nm=='Rest' or nm.startswith(('Blink','Mouth')):
  row['skinSelf']={}
  for p in by['head']+by['oral']:
   if not p.name.startswith(('Head','Oral')):continue
   wp,wf=wmesh(p.points,p.triangles);row['skinSelf'][p.name]=len(exact(wp,wf,np.ones(len(wf),bool)))
 pose.append(row);print('POSE',nm,[(k,v['total'])for k,v in row.items()if isinstance(v,dict)and'total'in v],row.get('skinSelf'),flush=True)
 out.write_text(json.dumps({'sha':hashlib.sha256(path.read_bytes()).hexdigest(),'V':sum(q['rawV']for q in ge),'T':sum(q['T']for q in ge),'parts':ge,'poses':pose,'timeSeconds':time.monotonic()-T0,'scope':'selected actual posed strict intersections, no coplanar/swept certificate. Native source self contacts separately known. No global pose all pairs.'},indent=2))
