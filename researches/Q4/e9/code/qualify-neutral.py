from pathlib import Path
import hashlib,json,collections
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image,ImageDraw,ImageFont
import sys
BASE=Path(__import__('os').environ['ANIMAKE_Q4E9_QA_DIR']);sys.path.insert(0,str(BASE))
from posed_glb import PosedGLB
from render_views import Camera,raster,clay,visible_edges
from scipy.spatial import cKDTree
D=Path(__import__('os').environ['ANIMAKE_Q4E9_SOURCE_DIR'])
NAMES=['Akari-Kira','Kimi']; PIN=['a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c','27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb'];
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=[];M=[];BOARD=Image.new('RGB',(1300,760),'#e5e9ed');dr=ImageDraw.Draw(BOARD);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',21);sf=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15)
dr.text((20,11),'Original neutral VRoid donor heads   |   only original camera-space geometry, no expression targets read',font=f,fill='#172737')
for row,(name,pin) in enumerate(zip(NAMES,PIN)):
 path=D/(name+'.vrm');assert sha(path)==pin;m=PosedGLB(path);meta=m.doc['extensions']['VRM']['meta'];headrows=[];record={'asset':name,'sha256':pin,'source_bytes':path.stat().st_size,'meta':{x:meta[x]for x in ('author','title','licenseName','otherPermissionUrl','otherLicenseUrl')},'viseme_bindings':[{k:x[k] for k in ('presetName','binds')}for x in m.doc['extensions']['VRM']['blendShapeMaster']['blendShapeGroups']if x['presetName']in ('a','i','u','e','o')],'parts':[]};out={};parts=m.parts();
 for n,k,l,p in m.surfaces():
  if m.nodes[n].get('mesh')!=0:continue
  P=np.asarray(next(t.points for t in parts if t.name==l));T=np.asarray(m.array(p['indices']),int).reshape(-1,3);U=np.unique(T);T=np.searchsorted(U,T);uv=np.asarray(m.array(p['attributes']['TEXCOORD_0']))[U];P=P[U];material=m.doc['materials'][p['material']]['name'];headrows.append((P,T));record['parts'].append({'material':material,'V':len(P),'T':len(T),'span_mm':(np.ptp(P,0)*1000).tolist()});
  if k not in (0,3,4):continue
  adj=[set()for _ in U]
  for a,b,c in T:adj[a].update((b,c));adj[b].update((a,c));adj[c].update((a,b))
  key=list(map(tuple,uv));key=[(x,tuple(sorted(key[j]for j in adj[i])))for i,x in enumerate(key)];out[k]=(P,T,key)
 M.append(out);R.append(record)
 skin=out[3][0].copy();centre=(skin.min(0)+skin.max(0))/2;P=np.concatenate([x[0]for x in headrows]);T=np.concatenate([x[1]+s for x,s in zip(headrows,np.cumsum([0]+[len(x[0])for x in headrows[:-1]]))]);baseheight=np.ptp(skin,0)[1];dr.text((15,49+row*350),name+'  ·  original neutral only',font=f,fill='#172737')
 for col,(yaw,wire)in enumerate([(180,False),(135,False),(90,False),(180,True)]):
  cam=Camera(centre,baseheight*1.14,yaw,0,(295,300));xyz=cam(P);hit,bar,dep=raster(xyz,T,cam.size,one_sided=False);im=clay(P,T,hit,cam);
  if wire: im[visible_edges(xyz,T,dep,cam.span*.0009)]=[55,72,96]
  BOARD.paste(Image.fromarray(im),(15+319*col,80+row*350));dr.text((19+319*col,355+row*350),["front","oblique45","profile","source wire"][col],font=sf,fill='#263d4b')
rec={'source_neutral_only':True,'source':R,'correspondence':{},'camera_note':'actual original head primitives, orthographic source look -Z, scale by neutral skin height for illustration only; no expression target accessor or motion evaluation read'}
for k in (0,3,4):
 a,b=[d[k]for d in M];P,TT,ak=a;Q,QQ,bk=b;g=collections.defaultdict(list);h=collections.defaultdict(list)
 for i,x in enumerate(ak):g[x].append(i)
 for i,x in enumerate(bk):h[x].append(i)
 assert {u:len(v)for u,v in g.items()}=={u:len(v)for u,v in h.items()};pi=np.array([ids[0]for ids in g.values()if len(ids)==1]);qi=np.array([h[ak[i]][0]for i in pi]);p,q=P[pi]-P[pi].mean(0),Q[qi]-Q[qi].mean(0);F=np.linalg.lstsq(p,q,rcond=None)[0];t=Q[qi].mean(0)-P[pi].mean(0)@F;pred=P@F+t;S=np.zeros(len(P),int);marg=[]
 for key,aa in g.items():
  bb=h[key];cost=np.linalg.norm(pred[aa,None]-Q[bb][None],axis=-1);i,j=linear_sum_assignment(cost);S[np.array(aa)[i]]=np.array(bb)[j];
  if len(aa)==2:marg.append(abs(cost[0,0]+cost[1,1]-cost[0,1]-cost[1,0])*1000)
 canon=lambda tt:set(min(tuple(np.roll(f,-j))for j in range(3))for f in tt)
 rec['correspondence'][str(k)]={'neutral_source_vertices':len(P),'distinct_keys':len(g),'bijective':len(np.unique(S))==len(Q),'directed_triangles':len(TT),'directed_triangle_match':len(canon(S[TT])&canon(QQ)),'neutral_affine_p95_mm':float(np.percentile(np.linalg.norm(pred-Q[S],axis=-1)*1000,95)),'twin_key_assignment_margin_min_mm':min(marg)if marg else None,'twin_key_groups':len(marg)}
Path('neutral-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');BOARD.save('neutral-qualification.jpg',quality=90);print(json.dumps(rec['correspondence'],indent=2));print(sha('neutral-qualification.json'),sha('neutral-qualification.jpg'))
