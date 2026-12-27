import json,hashlib,struct,numpy as np
from pathlib import Path
D=Path(__import__('os').environ['MANJU_E3_WORKDIR']);P=D/'rear85-final-portable/semantic-rig.glb';b=P.read_bytes();nv,nt=struct.unpack_from('<II',b,12);g=json.loads(b[20:20+nv]);start=20+nv+8;buf=b[start:];m=json.load(open(D/'rear85-final-audit/mesh-audit-input.json'));audit=m['report'];base=json.load(open(D/'hair-r85-base-section-receipt.json'))
print(hashlib.sha256(b).hexdigest(),len(b))
def read(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];k={'SCALAR':1,'VEC3':3,'VEC2':2,'VEC4':4}[a['type']];off=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',0);t=np.dtype(dt)
 return np.ndarray((a['count'],k),dtype=t,buffer=buf,offset=off,strides=(stride or k*t.itemsize,t.itemsize)).copy()
nodes={n['name']:n for n in g['nodes'] if 'mesh'in n}
report=[]
def metrics(V,N=None):
 c=V.mean(1);a=V-c[:,None,:];u=(V[:,0]-V[:,6])*.5;v=(V[:,3]-V[:,9])*.5;w=np.linalg.norm(u,axis=1);h=np.linalg.norm(v,axis=1);d=np.diff(c,axis=0);arc=np.linalg.norm(d,axis=1);tan=d/arc[:,None];turn=np.degrees(np.arccos(np.clip((tan[:-1]*tan[1:]).sum(1),-1,1)));side=u/np.maximum(w[:,None],1e-12);frame=np.degrees(np.arccos(np.clip((side[:-1]*side[1:]).sum(1),-1,1)));q=np.maximum(w,1e-12);s=np.maximum(h,1e-12)
 j=np.arange(len(w));mask=(j>=3)&(j<=len(w)-5);smask=mask[1:]&mask[:-1];tm=mask[1:-1]
 return dict(length=float(arc.sum()),turnMax=float(turn[tm].max()),turnP90=float(np.percentile(turn[tm],90)),frameMax=float(frame[smask].max()),frameP90=float(np.percentile(frame[smask],90)),widthRatioP90=float(np.percentile(np.maximum(w[1:]/q[:-1],w[:-1]/q[1:])[smask],90)),widthRatioMax=float(np.maximum(w[1:]/q[:-1],w[:-1]/q[1:])[smask].max()),thickRatioP90=float(np.percentile(np.maximum(h[1:]/s[:-1],h[:-1]/s[1:])[smask],90)),thickRatioMax=float(np.maximum(h[1:]/s[:-1],h[:-1]/s[1:])[smask].max()),normalTurnP90=float(np.percentile(np.degrees(np.arccos(np.clip(np.sum(N[1:]*N[:-1],axis=2),-1,1)))[smask],90)) if N is not None else None,arc=arc.tolist(),w=w.tolist(),h=h.tolist(),turn=turn.tolist(),frame=frame.tolist(),center=c.tolist())
count=0
for i,r in enumerate(audit):
 n=next(n for k,n in nodes.items()if k.startswith(f'hair_{i:02d}_'))
 prim=g['meshes'][n['mesh']]['primitives'][0];v=read(prim['attributes']['POSITION']);ix=read(prim['indices']).reshape(-1);normal=read(prim['attributes']['NORMAL']);assert np.array_equal(v,np.asarray(m['P'][i],np.float32)),i;assert np.array_equal(ix,np.asarray(m['F'][i]).ravel()),i;count+=len(ix)//3
 if i==0:continue
 N=r['around'];st=r['stations'];assert N==12 and len(v)==(st+1)*N+2
 V=v[:(st+1)*N].reshape(st+1,N,3).astype(float);Nor=normal[:(st+1)*N].reshape(st+1,N,3).astype(float);q=base[i-1];S=q['sections'];assert q['name']==r['name'];v0=np.array([[np.array(t['center'])+t['halfWidth']*np.array(t['side'])*np.cos(j/12*2*np.pi)+t['halfThickness']*np.array(t['normal'])*np.sin(j/12*2*np.pi) for j in range(12)] for t in S]);rep=metrics(V,Nor);base0=metrics(v0)
 report.append(dict(index=i,name=r['name'],layer=r['layer'],faces=len(ix)//3,verts=len(v),base=base0,actual=rep))
out={'sourceSHA':hashlib.sha256(b).hexdigest(),'physical73ActualTriangles':count,'scope':'actual ordinary indexed GLB geometry P/I exact against original R85 audit; base source replay uses actual role guide and observed67 guide edits but no subsequent root extension, collision clearances or direct section sculptures; local metrics exclude first3/last4 rings','rows':report}
json.dump(out,open(D/'hair-r85-physical-sweep-diagnostic.json','w'),indent=1)
for r in sorted(report,key=lambda q:q['actual']['turnMax'],reverse=True)[:15]:
 a=r['actual'];b=r['base'];print(r['index'],r['name'],'turn %.1f→%.1f, twist %.1f→%.1f, width ratio %.2f→%.2f, thickness %.2f→%.2f,normP90 %.1f'%(b['turnMax'],a['turnMax'],b['frameMax'],a['frameMax'],b['widthRatioMax'],a['widthRatioMax'],b['thickRatioMax'],a['thickRatioMax'],a['normalTurnP90']))
print('selected front/rear:')
for r in report:
 if 41<=r['index']<=54:
  a=r['actual'];b=r['base'];print(r['index'],r['name'],'turn %.1f→%.1f, twist %.1f→%.1f, width %.2f→%.2f, thickness %.2f→%.2f,normP90 %.1f'%(b['turnMax'],a['turnMax'],b['frameMax'],a['frameMax'],b['widthRatioMax'],a['widthRatioMax'],b['thickRatioMax'],a['thickRatioMax'],a['normalTurnP90']))
