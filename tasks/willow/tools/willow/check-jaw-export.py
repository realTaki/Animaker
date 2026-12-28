"""Physical fixed mandibular ink. Real GLB rest and morph positions and
actual standard-loader posed geometry; not a per-camera mask."""
from pathlib import Path
import sys,json,hashlib,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import exact,cross_exact,mesh
from topology_gate import GLB
from hair_pose_manifest import manifest as hair_manifest,read_pose
p=Path(sys.argv[1]);folder=Path(sys.argv[2]);g=GLB(p);m=json.loads((folder/'manifest.json').read_text())
assert m['assetSHA']==hashlib.sha256(p.read_bytes()).hexdigest()
expected=[('standing',0),('greet',0),('offer',0),('Cloth turn and rest',.85),('Cloth turn and rest',1.2),('Joyful smile',1.5),('Natural blink',.44),('Closed-lip eye smile',1.5)]
assert [(q['clip'],q['time'])for q in m['poses']]==expected
assert len({q['file']for q in m['poses']})==8 and all(Path(q['file']).name==q['file']for q in m['poses'])
head='Explicit low polygon head';jaw='Fixed mandibular ink'
def selected_cross(x,f,y,j):
 t=x[f];v=y[j];lo=v.min((0,1));hi=v.max((0,1));mask=((t.max(1)>=lo)&(t.min(1)<=hi)).all(1)
 if not mask.any():return 0
 return len(cross_exact(x,f,y,j,selected_a=mask))
def check(x,f,y,j):
 s=len(exact(y,j,np.ones(len(j),bool)));c=selected_cross(x,f,y,j)
 area=np.linalg.norm(np.cross(y[j[:,1]]-y[j[:,0]],y[j[:,2]]-y[j[:,0]]),axis=1).min()
 assert s==c==0 and area>1e-13,(s,c,area)
 return {'jawSelf':s,'jawHead':c,'minDoubleArea':float(area)}
names=[q['name'] for q in g.doc['nodes'] if 'mesh'in q]
hair=[n for n in names if n in ('Cream crown','Inner scalp curtain')or n.endswith(' solid')]
optics=[n for n in names if n.startswith(('White of eye ','Iris dark limbus ','Iris blue ','Pupil ','Lower iris blush ','Upper specular light ','Physical eyelid ink ','Upper lid fold ','Warm eyebrow ','Mouth ','Auricle '))]
assert len(hair)==20 and len(optics)==23
rows=[]
for w in [{},{'Joy':.5},{'Joy':1},{'Blink':.5},{'Blink':1},{'ClosedSmile':.5},{'ClosedSmile':1},{'Blink':1,'ClosedSmile':1},{'Joy':.045,'Blink':1}]:
 x,f=mesh(p,head,0,w)[1:3];y,j=mesh(p,jaw,0,w)[1:3]
 result=check(x,f,y,j)
 # Additional contact against actual other parts in the fixed anatomical
 # frame. Do not rely on the separately checked jaw-to-head pair.
 others={}
 for n in [*hair,*optics]:
  names=g.sample(n,0)['morphs'] or [];v,k=mesh(p,n,0,{x:y for x,y in w.items() if x in names})[1:3]
  count=selected_cross(v,k,y,j)
  if count:others[n]=count
 assert not others,others
 rows.append({'morphs':w,'otherPartsStrict':others,**result})
poses=[]
hair_dir=folder.parent/'hair-audit';hm,records=hair_manifest(hair_dir,p)
hair_paths={(q['pose'],float(q['time'])):hair_dir/q['file'] for q in hm['poses']}
for r in m['poses']:
 b=(folder/r['file']).read_bytes();assert hashlib.sha256(b).hexdigest()==r['sha256']
 d=json.loads(b);assert d['clip']==r['clip'] and d['time']==r['time'];z={q['name']:q for q in d['meshes']};a,c=z['Explicit_low_polygon_head'],z['Fixed_mandibular_ink']
 assert a['weights']==c['weights']
 def unpack(q):return np.asarray(q['positions'],float).reshape(-1,3),np.asarray(q['indices'],int).reshape(-1,3)
 x,f=unpack(a);y,j=unpack(c);assert np.array_equal(f,np.asarray(g.sample(head,0)['idx']).reshape(-1,3)) and np.array_equal(j,np.asarray(g.sample(jaw,0)['idx']).reshape(-1,3))
 other={}
 key=(d['clip'],float(d['time']))
 if key in hair_paths:
  data=read_pose(hair_paths[key],hm,records)
  for o in data['meshes']:
   if o['kind']!='hair':continue
   v,k=unpack(o);count=selected_cross(v,k,y,j)
   if count:other[o['name']]=count
  assert not other,other
 poses.append({'clip':d['clip'],'time':d['time'],'weights':a['weights'],'actualHairAudited':key in hair_paths,'jawHairStrict':other,**check(x,f,y,j)})
assert len(poses)==8 and sum(q['actualHairAudited']for q in poses)==5
out={'assetSHA':m['assetSHA'],'restMorphChecks':rows,'actualPoses':poses};(folder/'jaw-gate.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
