from pathlib import Path
import argparse, hashlib, importlib.util, json, struct, time
import numpy as np

EXPECTED={'R192':'6aaa642db1cdfc65314b159363fd39cc49a7f5d9763d17503836ef3a1e3ca2b4','R193':'5bc55dd48c403fb38bcf718d81e7478ff1ab1a7eb4342a447662484bb90cdd57','R194':'e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775'}
EXACT_GATE='67459475126b63a0faef380e3437f00b0dd67541a7db2b31f9f82c8d0e06f36a'
WEIGHTS=[0.]+[(i+.37)/17 for i in range(17)]+[1.]
def hashb(x):return hashlib.sha256(x).hexdigest()
def arrhash(a):return hashb(np.ascontiguousarray(a).tobytes())
def read_glb(p,arm):
 raw=p.read_bytes()
 assert hashb(raw)==EXPECTED[arm],(arm,'source SHA')
 magic,version,total,L,kind=struct.unpack_from('<4sIIII',raw)
 assert (magic,version,total,kind)==(b'glTF',2,len(raw),0x4e4f534a)
 g=json.loads(raw[20:20+L]); bl,bt=struct.unpack_from('<II',raw,20+L);assert bt==0x004e4942
 b=memoryview(raw)[28+L:28+L+bl]
 def arr(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]
  assert 'sparse' not in a and v.get('buffer',0)==0
  t=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
  n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  return np.ndarray((a['count'],n),dtype=t,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*t.itemsize),t.itemsize)).copy()
 def mesh(node):
  m=g['meshes'][node['mesh']];pr,=m['primitives'];t=m['extras']['targetNames'].index('Lips_part')
  return {'P':arr(pr['attributes']['POSITION']), 'D':arr(pr['targets'][t]['POSITION']),
          'I':arr(pr['indices']).reshape(-1,3), 'attrs':{k:arr(v) for k,v in pr['attributes'].items()},
          'rings':pr.get('extras',{}).get('realMeshEdgeLoops',{}).get('Oral.seam')}
 eye=[n for n in g['nodes'] if n.get('extras',{}).get('role')=='editable.head'];assert len(eye)==1
 pen=[n for n in g['nodes'] if n.get('name','').replace('_',' ').lower()=='continuous neutral mouth'];assert len(pen)==(arm=='R192')
 return mesh(eye[0]), mesh(pen[0]) if pen else None

def analyze(mesh,pen,selected,exact):
 P,D,F=mesh['P'].astype(float),mesh['D'].astype(float),mesh['I'].astype(int)
 tri0=P[F[selected]];N0=np.cross(tri0[:,1]-tri0[:,0],tri0[:,2]-tri0[:,0]);n0=np.linalg.norm(N0,axis=1);iv=mesh['rings'][4]
 rows=[]
 for w in WEIGHTS:
  t=time.monotonic();V=P+w*D
  tri=V[F[selected]];N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nn=np.linalg.norm(N,axis=1)
  dots=np.divide((N*N0).sum(1),nn*n0,out=np.zeros_like(nn),where=(nn*n0)>0)
  xy=V[iv,:2]*1000
  area=float(abs(xy[:,0]@np.roll(xy[:,1],1)-xy[:,1]@np.roll(xy[:,0],1))/2)
  bad=exact(V,F,selected)
  cross=0;pen_self=0
  if pen:
   Q=pen['P'].astype(float)+w*pen['D'].astype(float);J=pen['I'].astype(int)
   PP=np.concatenate([V,Q]);FF=np.concatenate([F,J+len(V)])
   sel=np.r_[np.zeros(len(F),bool),np.ones(len(J),bool)]
   hit=exact(PP,FF,sel); cross=int(np.sum(hit[:,0]<len(F)));pen_self=len(hit)-cross
  rows.append({'w':w,'strict_head':len(bad),'strict_pen_head':cross,'strict_pen_self':pen_self,
               'degenerate':int(np.sum(nn<=1e-12)),'normal_dot_min':float(np.min(dots)),
               'normal_over90':int(np.sum(dots<0)),'ring4_projected_mm2':area,
               'seconds':time.monotonic()-t,'first_head_pairs':bad[:4].tolist()})
  print(f'{w:.6f} self{len(bad)} pen{cross} dot{min(dots):.4f} area{area:.3f}',flush=True)
 return rows
def main():
 ap=argparse.ArgumentParser()
 for k in ('r192','r193','r194','strict_gate','out'):ap.add_argument('--'+k,required=True,type=Path)
 a=ap.parse_args();assert hashb(a.strict_gate.read_bytes())==EXACT_GATE
 spec=importlib.util.spec_from_file_location('gate',a.strict_gate);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 data={arm:read_glb(getattr(a,arm.lower()),arm) for arm in EXPECTED}
 ref=data['R194'][0]
 keys=['TEXCOORD_0','TEXCOORD_1','JOINTS_0','WEIGHTS_0']
 # Exact source coupling and source vertex ID basis, not tolerance matching.
 topology={arm:{'indices':bool(np.array_equal(x['I'],ref['I'])),'oral_rings':x['rings']==ref['rings'],
                 **{k:bool(np.array_equal(x['attrs'][k],ref['attrs'][k])) for k in keys}}
           for arm,(x,_) in data.items()}
 assert all(all(t.values()) for t in topology.values())
 assert len(ref['P'])==8954 and len(ref['I'])==17904 and len(ref['rings'])==7
 vertices=np.unique(np.concatenate([np.array(ref['rings']).ravel(),*[np.flatnonzero(np.linalg.norm(x['D'],axis=1)>1e-10) for x,_ in data.values()]]))
 selected=np.isin(ref['I'],vertices).any(1)
 # Only actual R193 old delta, held fixed rest and other attributes.
 data['R194_oldD']=({**ref,'D':data['R193'][0]['D']},None)
 out={'scope':'Actual prior GLB authoring stages, newly sampled local bind-space morph. No held source expression truth. Counterfactual oldD tests only actual transferred position delta; other historic changes confounded.',
      'asset_sha256':EXPECTED,'strict_gate_sha256':EXACT_GATE,'topology_exact':topology,
      'head_vertices':len(ref['P']),'head_triangles':len(ref['I']),
      'selected_vertices':len(vertices),'selected_faces':int(selected.sum()),'weights':WEIGHTS,'arms':{}}
 for k,(m,p) in data.items():
  print(k,flush=True)
  x=analyze(m,p,selected,mod.exact)
  out['arms'][k]={'head_P_sha':arrhash(m['P']),'head_I_sha':arrhash(m['I']),'head_D_sha':arrhash(m['D']),'pen_triangles':0 if p is None else len(p['I']),'rows':x,
    'rest_strict_head':x[0]['strict_head'],'interior_bad_head_count':sum(r['strict_head']>0 for r in x[1:-1]),
    'max_strict_head':max(r['strict_head'] for r in x),'max_strict_pen_head':max(r['strict_pen_head'] for r in x),
    'min_relative_normal_dot':min(r['normal_dot_min'] for r in x),'max_degenerate':max(r['degenerate'] for r in x),
    'monotone_area':all(q['ring4_projected_mm2']>p['ring4_projected_mm2'] for p,q in zip(x,x[1:]))}
 out['gates']={'neutral_only_misses':any(a['rest_strict_head']==0 and a['interior_bad_head_count']>0 for k,a in out['arms'].items() if k in ['R192','R193']),
               'R194_sampled_geometry':out['arms']['R194']['max_strict_head']==0 and out['arms']['R194']['max_degenerate']==0 and out['arms']['R194']['monotone_area'] and out['arms']['R194']['pen_triangles']==0}
 a.out.write_text(json.dumps(out,indent=2))
 print({k:{x:v for x,v in a.items() if x in ['rest_strict_head','interior_bad_head_count','max_strict_head','max_strict_pen_head','min_relative_normal_dot','max_degenerate','monotone_area']} for k,a in out['arms'].items()},flush=True)
 print(out['gates'],flush=True)
if __name__=='__main__':main()
