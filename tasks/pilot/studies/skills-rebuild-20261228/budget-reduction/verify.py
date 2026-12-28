import struct,json,sys,hashlib,collections,os
from pathlib import Path
import numpy as np
B=Path(os.environ['PILOT_BASELINE']);D=Path('.');r=json.load(open('compressed.json'))
def load(p):
 a=p.read_bytes();l=struct.unpack_from('<I',a,12)[0];g=json.loads(a[20:20+l]);b=a[28+l:]
 def get(i):
  x=g['accessors'][i];v=g['bufferViews'][x['bufferView']];z={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[x['type']];t={5126:'<f4',5125:'<u4',5123:'<u2'}[x['componentType']]
  return np.frombuffer(b,dtype=t,count=x['count']*z,offset=v.get('byteOffset',0)+x.get('byteOffset',0)).reshape(-1,z)
 return g,get
a,A=load(B/'candidate.glb');b,C=load(D/'compressed.glb');assert a['nodes']==b['nodes'] and a['materials']==b['materials'] and a['scenes']==b['scenes'];checks=[];idsall=[]
for i,(x,y,rr) in enumerate(zip(a['meshes'],b['meshes'],r['meshes'])):
 assert x['name']==y['name']==rr['name'];assert x['extras']==y['extras']
 u=x['primitives'][0];v=y['primitives'][0];ids=np.arange(rr['originalV'])if rr['retainedIds'] is None else np.asarray(rr['retainedIds']);idsall.append(ids)
 for k,z in u['attributes'].items():assert np.array_equal(A(z)[ids],C(v['attributes'][k])),(rr['name'],k)
 if rr['retainedIds'] is None:assert np.array_equal(A(u['indices']),C(v['indices']))
 # aperture boundary exact original positions and index-edge directions, after mapping retained indices.
 if rr['name'].startswith('Head skin'):
  def edges(F):
   q=collections.Counter(tuple(sorted((int(x),int(y))))for a in F for x,y in zip(a,np.roll(a,-1)));return {k for k,v in q.items()if v==1}
  assert edges(A(u['indices']).reshape(-1,3))==edges(ids[C(v['indices']).reshape(-1,3)])
 checks.append({'name':rr['name'],'retained':len(ids),'attributesExact':True})
for i,j in zip(a['skins'],b['skins']):assert i['joints']==j['joints'] and np.array_equal(A(i['inverseBindMatrices']),C(j['inverseBindMatrices']))
for i,j in zip(a['animations'],b['animations']):
 assert i['name']==j['name']and i['channels']==j['channels']
 for s,t in zip(i['samplers'],j['samplers']):
  assert s['interpolation']==t['interpolation'] and np.array_equal(A(s['input']),C(t['input'])) and np.array_equal(A(s['output']),C(t['output']))
p=json.load(open(B/'final-posed-readback.json'));q=json.load(open(D/'posed-readback.json'));data=[]
for x,y in zip(p['posedArrays'],q['posedArrays']):
 assert x['clip']==y['clip']and x['t']==y['t'];e=[]
 for i,(z,w) in enumerate(zip(x['meshPositions'],y['meshPositions'])):
  assert z['name']==w['name'];u=np.asarray(z['P']).reshape(-1,3);v=np.asarray(w['P']).reshape(-1,3);e.append(float(np.max(abs(u[idsall[i]]-v))))
 data.append({'clip':x['clip'],'t':x['t'],'maxRetainedPoseDelta_m':max(e)})
z={'all151_retained_attributes_exact':len(checks)==151,'actual_151_nodes_materials_exact':True,'eye_aperture_boundary_ids_exact':True,'animations_and_IBMs_exact':True,'poses':data,'checks':checks};Path('verification.json').write_text(json.dumps(z,indent=2));print('verified',len(checks),data)
