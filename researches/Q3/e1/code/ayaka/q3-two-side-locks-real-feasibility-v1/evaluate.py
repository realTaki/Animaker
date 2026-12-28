"""Actual source geometry and new held views are first opened here after joint freeze."""
from pathlib import Path
import json,hashlib,sys,os
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
from ribbon import geometry,evaluate,Y0,Y1,ROWS,COLS
D=Path(__file__).resolve().parent;B=D.parent/'q3-visible-marker-selection-real-v1';T=D.parent/'q3-targeted-side-views-real-v1'
HELD=[(18,-12),(78,18),(138,6),(198,-18),(258,12),(318,-6)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verified():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/k)==h for k,h in f['files'].items());assert not list((D/'evaluation').iterdir())
 assert sha(T/'candidate/T.json')==f['anchorCandidateSHA256']
 return f
def clip(P,F):
 cache={};V=[];G=[]
 def add(q):
  key=tuple(np.round(q,10))
  if key not in cache:cache[key]=len(V);V.append(q.copy())
  return cache[key]
 for face in F:
  poly=P[face].copy()
  for y,s in [(Y0,1),(Y1,-1)]:
   if len(poly)<3:break
   out=[]
   for a,b in zip(poly,np.roll(poly,-1,axis=0)):
    da=s*(a[1]-y);db=s*(b[1]-y)
    if da>=0:out.append(a)
    if da*db<0:
     p=a+da/(da-db)*(b-a);p[1]=y;out.append(p)
   poly=np.asarray(out)
  if len(poly)<3:continue
  for i in range(1,len(poly)-1):
   p=np.array([poly[0],poly[i],poly[i+1]])
   if np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))>1e-12:
    js=[add(q)for q in p]
    if len(set(js))==3:G.append(js)
 return np.asarray(V),np.asarray(G,np.int32)
def join(items):
 V=[];F=[];I=[];n=0
 for lab,p,f in items:
  V.append(p);F.append(f+n);I=np.r_[I,np.full(len(f),lab,np.int32)];n+=len(p)
 return np.concatenate(V),np.concatenate(F),np.asarray(I,np.int32)
def topology(P,F,exact):
 ed=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)));di=Counter((int(a),int(b))for f in F for a,b in zip(f,np.roll(f,-1)))
 adj={}
 for a,b in ed:adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
 seen=set();nc=0
 for a in adj:
  if a not in seen:
   nc+=1;queue=[a];seen.add(a)
   while queue:
    u=queue.pop()
    for v in adj[u]-seen:seen.add(v);queue.append(v)
 boundary=[e for e,m in ed.items()if m==1];vb=set(v for e in boundary for v in e)
 t=P[F];area=.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
 return {'vertices':len(P),'triangles':len(F),'components':nc,'Euler':len(P)-len(ed)+len(F),'boundaryEdges':len(boundary),'boundaryVertices':len(vb),'unused':len(P)-len(np.unique(F)),'nonManifold':sum(m>2 for m in ed.values()),'badWinding':sum(m==2 and di[a,b]!=di[b,a]for (a,b),m in ed.items()),'degenerate':int(np.sum(area<=1e-12)),'minAreaM2':float(area.min()),'strictSelfPairs':len(exact(P,F,np.ones(len(F),bool))),'boundaryOnlyExpected':vb==set([*range(COLS),*range((ROWS-1)*COLS,ROWS*COLS),*(i*COLS for i in range(ROWS)),*(i*COLS+COLS-1 for i in range(ROWS))])}
def sample(P,F):
 rng=np.random.default_rng(421);t=P[F];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;tri=t[rng.choice(len(t),10000,p=a/a.sum())];u=np.sqrt(rng.random(10000));v=rng.random(10000)
 return (1-u[:,None])*tri[:,0]+(u*(1-v))[:,None]*tri[:,1]+(u*v)[:,None]*tri[:,2]
def rms(S,G):
 x=sample(*S);y=sample(*G);a=cKDTree(y).query(x)[0];b=cKDTree(x).query(y)[0];return float(np.sqrt((np.mean(a*a)+np.mean(b*b))/2)*1000)
def localmetrics(P,F,r,normals,exact):
 q=np.asarray(r['controls']);v,f=geometry(q);assert np.array_equal(v,P)and np.array_equal(f,F)
 top=topology(P,F,exact);_,C,E,W,H=evaluate(q,np.linspace(0,1,41),[-1,0,1]);u=np.diff(C,axis=0);u/=np.linalg.norm(u,axis=1)[:,None];turn=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)))
 _,_,e,_,_=evaluate(q,np.linspace(0,1,ROWS),[-1,0,1]);roll=np.degrees(np.arccos(np.clip((e[1:]*e[:-1]).sum(1),-1,1)))
 N=normals(P,F).reshape(ROWS,COLS,3);nd=np.degrees(np.arccos(np.clip((N[1:]*N[:-1]).sum(2),-1,1)));continuity={'maxFineCenterTurnDegrees':float(turn.max()),'maxWidthAxisStepDegrees':float(roll.max()),'normalLongitudinalP95Degrees':float(np.percentile(nd,95)),'minHalfWidthMm':float(W.min()),'maxCamberMm':float(np.abs(H).max()),'rootAndEndYMaxError':float(max(np.max(abs(P[:COLS,1]-Y0)),np.max(abs(P[-COLS:,1]-Y1))))}
 passed=top['vertices']==85 and top['triangles']==128 and top['components']==1 and top['Euler']==1 and top['boundaryEdges']==40 and top['boundaryVertices']==40 and top['boundaryOnlyExpected']and not any(top[k]for k in ['unused','nonManifold','badWinding','degenerate','strictSelfPairs'])and np.isfinite(P).all() and continuity['maxFineCenterTurnDegrees']<=15 and continuity['maxWidthAxisStepDegrees']<=20 and continuity['normalLongitudinalP95Degrees']<=25 and W.min()>0 and continuity['rootAndEndYMaxError']<1e-12
 return {'topology':top,'continuity':continuity,'pass':bool(passed)}
def clearance(parts,context,exact):
 P,F,I=join([(2,*parts[0]),(3,*parts[1]),(4,*context)]);q=exact(P,F,I<4);cc=Counter('-'.join(map(str,sorted([int(I[a]),int(I[b])])))for a,b in q)
 return {'byPartPair':dict(cc),'internalPairs':cc['2-2']+cc['3-3'],'interPartPairs':cc['2-3'],'contextPairs':cc['2-4']+cc['3-4'],'total':len(q)}
def gap(masks):
 a,b=masks;g=np.zeros_like(a)
 for j,(x,y)in enumerate(zip(a,b)):
  p=np.flatnonzero(x);q=np.flatnonzero(y)
  if len(p)==0 or len(q)==0:continue
  if p[-1]<q[0]:g[j,p[-1]+1:q[0]]=True
  elif q[-1]<p[0]:g[j,q[-1]+1:p[0]]=True
 return g
def metrics(sm,sd,m,d):
 un=sm|m;inter=sm&m;n=int(sm.sum());shared=int(inter.sum())
 return {'sourcePixels':n,'candidatePixels':int(m.sum()),'sharedPixels':shared,'IoU':float(shared/un.sum())if un.any()else None,'depthMAEMm':float(np.mean(np.abs(sd[inter]-d[inter]))*1000)if shared else None,'evaluable':bool(n>=20 and shared>0)}
def main():
 fz=verified()
 # Only after verified frozen fit, import actual original source oracle and private actual geometry.
 sys.path.insert(0,str(B))
 from source_oracle import source,render as scene
 from photometry import camera,render,color,normals
 qa=os.environ['ANIMAKER_QA_DIR']
 sys.path.insert(0,qa);from strict_crossing_gate import exact
 P,F,I,_,stats=source()
 S=[clip(P,F[I==k])for k in [2,3]];context=(P,F[(I!=2)&(I!=3)])
 data={'source':S};result={};reports={}
 sourceTopology=[topology(*q,exact)for q in S];sourceClearance=clearance(S,context,exact)
 for arm in ['A','B']:
  a=np.load(D/f'candidate/{arm}.npz');rep=json.loads((D/f'candidate/{arm}-controls.json').read_text());parts=[(a[f'P{k}'],a[f'F{k}'])for k in [2,3]];data[arm]=parts
  result[arm]={'parts':[{'component':k,'trueSurfaceRMSMm':rms(S[j],parts[j]),'physical':localmetrics(*parts[j],rep[j],normals,exact),'fit':{n:r for n,r in rep[j].items()if n not in ['controls','initControls']},'held':[]}for j,k in enumerate([2,3])],'clearance':clearance(parts,context,exact),'heldGap':[],'contextVisible':[]}
  reports[arm]=rep
 board=Image.new('RGB',(6*220+130,3*235+100),(247,247,247));draw=ImageDraw.Draw(board);ft=ImageFont.truetype('DejaVuSans.ttf',15);fs=ImageFont.truetype('DejaVuSans.ttf',12)
 draw.text((8,4),'Actual Ayaka fixed pendants middle spans only: true source vs A masks-only / B masks + solved surface anchors',font=ft,fill='black')
 draw.text((8,26),'Held true neutral geometry, original cut shape, same source cameras. Open crop boundaries are explicit; no unseen tips/roots.',font=fs,fill='black')
 cb=Image.new('RGB',(6*220+130,3*235+80),(247,247,247));cd=ImageDraw.Draw(cb);cd.text((8,4),'Actual held source context: source cropped spans / masks-only A / masks+anchors B, same remaining actual context',font=ft,fill='black')
 for i,ang in enumerate(HELD):
  cam=camera(*ang);sm=[];sd=[];sn=[]
  for g in S:
   m,d,n=render(*g,cam);sm.append(m);sd.append(d);sn.append(n)
  gap0=gap(sm);scene0=join([(2,*S[0]),(3,*S[1]),(4,*context)]);vi0,rgb0=scene(*scene0,cam)
  allsrc=sm[0]|sm[1];px=np.argwhere(allsrc);lo=np.maximum(px.min(0)-12,0);hi=np.minimum(px.max(0)+13,720)
  # Common source-derived physical display crop, not an evaluation region.
  a=max(hi-lo);cent=(lo+hi)//2;lo=np.maximum(cent-a//2,0);hi=np.minimum(lo+a,720)
  x=130+i*220;draw.text((x+5,54),f'{ang[0]}°/{ang[1]}°',font=fs,fill='black');cd.text((x+5,42),f'{ang[0]}°/{ang[1]}°',font=fs,fill='black')
  for j,name in enumerate(['source','A','B']):
   parts=data[name]
   if name=='source':M,Q,N=sm,sd,sn;vi,rgb=vi0,rgb0
   else:
    M=[];Q=[];N=[]
    for z,p in enumerate(parts):
     m,d,n=render(*p,cam);M.append(m);Q.append(d);N.append(n)
     result[name]['parts'][z]['held'].append({'angle':ang,**metrics(sm[z],sd[z],m,d)})
    result[name]['heldGap'].append({'angle':ang,'trueGapPixels':int(gap0.sum()),'falseFill':int((gap0&(M[0]|M[1])).sum())})
    vi,rgb=scene(*join([(2,*parts[0]),(3,*parts[1]),(4,*context)]),cam)
    result[name]['contextVisible'].append({'angle':ang,'parts':[{'component':k,'sourceVisiblePixels':int((vi0==k).sum()),'candidateVisiblePixels':int((vi==k).sum()),'contextVisibleIoU':float(((vi0==k)&(vi==k)).sum()/((vi0==k)|(vi==k)).sum())if ((vi0==k)|(vi==k)).any()else None}for k in [2,3]]})
   ii=np.full((720,720,3),[242,240,238],np.uint8);front=Q[0]>=Q[1]
   for z in range(2):
    use=M[z]&(front if z==0 else ~front);cr=color(M[z],N[z],base=(166,147,204)if z==0 else (185,163,121));ii[use]=cr[use]
   yy=76+j*235;tile=Image.fromarray(ii[lo[0]:hi[0],lo[1]:hi[1]]).resize((210,210));board.paste(tile,(x+5,yy))
   cb.paste(Image.fromarray(rgb[lo[0]:hi[0],lo[1]:hi[1]]).resize((210,210)),(x+5,60+j*235))
   if i==0:draw.text((8,yy+95),name,font=ft,fill='black');cd.text((8,155+j*235),name,font=ft,fill='black')
  print('held',ang,flush=True)
 for n,r in result.items():
  for p in r['parts']:
   held=p['held'];defined=[v for v in held if v['sourcePixels']>=20];valid=[v for v in defined if v['evaluable']];p.update({'evaluableCameras':len(valid),'sourceSupportedCameras':len(defined),'meanHeldIoU':float(np.mean([v['IoU']for v in defined]))if defined else None,'meanHeldDepthMAEMm':float(np.mean([v['depthMAEMm']for v in valid]))if valid else None})
  r['meanRMSMm']=float(np.mean([p['trueSurfaceRMSMm']for p in r['parts']]))
  r['meanHeldIoU']=float(np.mean([p['meanHeldIoU']for p in r['parts']]))if all(p['meanHeldIoU']is not None for p in r['parts'])else None
  r['meanHeldDepthMAEMm']=float(np.mean([p['meanHeldDepthMAEMm']for p in r['parts']]))if all(p['meanHeldDepthMAEMm']is not None for p in r['parts'])else None
  r['totalGapPixels']=sum(v['trueGapPixels']for v in r['heldGap']);r['totalGapFill']=sum(v['falseFill']for v in r['heldGap'])
 a,b=result['A'],result['B']
 gate={'bothPhysicalTopologyContinuity':all(p['physical']['pass']for r in [a,b]for p in r['parts']),
       'bothActualClearance':all(r['clearance']['total']==0 for r in [a,b]),
       'absoluteRMS':all(p['trueSurfaceRMSMm']<=2.5 for p in b['parts']),
       'absoluteDepth':all(p['meanHeldDepthMAEMm']is not None and p['meanHeldDepthMAEMm']<=2.5 for p in b['parts']),
       'absoluteIoU':all(p['meanHeldIoU']is not None and p['meanHeldIoU']>=.65 for p in b['parts']),
       'heldCoverage':all(p['evaluableCameras']>=4 for p in b['parts']),
       'negativeSpace':b['totalGapFill']<=.01*b['totalGapPixels']if b['totalGapPixels'] else None,
       'relativeRMSGain':b['meanRMSMm']<=.9*a['meanRMSMm'],
       'relativeDepthGain':all(r['meanHeldDepthMAEMm']is not None for r in [a,b])and b['meanHeldDepthMAEMm']<=.9*a['meanHeldDepthMAEMm'],
       'relativeIoUNoRegression':all(r['meanHeldIoU']is not None for r in [a,b])and b['meanHeldIoU']>=a['meanHeldIoU']-.02}
 out={'sourceScope':'actual cut C2/C3 pendant middle only, hair-material actual context; no upper/lower source endpoints or full hair','sourceTopology':sourceTopology,'sourceClearance':sourceClearance,'sourceStats':stats,'results':result,'gate':gate,'numericPass':all(v is True for k,v in gate.items()if k!='negativeSpace')and gate['negativeSpace']is not False,'independentVisualGate':'pending','freezeSHA256':sha(D/'candidate-freeze.json')}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 board.save(D/'evaluation/held-isolated-private.jpg',quality=91);cb.save(D/'evaluation/held-context-private.jpg',quality=91)
 for n,r in result.items():print(n,r['meanRMSMm'],r['meanHeldIoU'],r['meanHeldDepthMAEMm'],r['clearance'],r['totalGapPixels'],r['totalGapFill'])
 print(gate,'numeric pass',out['numericPass'])
if __name__=='__main__':main()
