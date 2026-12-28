"""One root seating from the original actual fixed-pigment GLB geometry."""
import json,hashlib,struct
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/'dist'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_glb(path):
 raw=Path(path).read_bytes(); magic,v,size=struct.unpack_from('<4sII',raw);assert (magic,v,size)==(b'glTF',2,len(raw))
 n,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A
 j=json.loads(raw[20:20+n]);off=20+n;length,t=struct.unpack_from('<II',raw,off);assert t==0x004E4942
 return j,bytearray(raw[off+8:off+8+length])
def accessor(j,b,i):
 a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
 o=v.get('byteOffset',0)+a.get('byteOffset',0);return np.ndarray((a['count'],w),dt,buffer=b,offset=o,strides=(v.get('byteStride',w*dt.itemsize),dt.itemsize))
def named(j,name):
 n=next(n for n in j['nodes'] if n.get('extras',{}).get('originalName')==name);return n,j['meshes'][n['mesh']]['primitives'][0]
def arrays(j,b,name):
 _,q=named(j,name);return accessor(j,b,q['attributes']['POSITION']).astype(float),accessor(j,b,q['indices']).astype(int).reshape(-1,3)
def closest(x,T):
 # Closest point on each triangle: inside plane projection or nearest clamped edge.
 a,b,c=T.transpose(1,0,2);ab=b-a;ac=c-a;ap=x-a;n=np.cross(ab,ac);n/=np.linalg.norm(n,axis=1)[:,None]
 projection=x-(np.sum(ap*n,1))[:,None]*n;dif=projection-a
 aa=np.sum(ab*ab,1);bb=np.sum(ac*ac,1);abac=np.sum(ab*ac,1);den=aa*bb-abac**2
 u=(np.sum(dif*ab,1)*bb-np.sum(dif*ac,1)*abac)/den
 v=(np.sum(dif*ac,1)*aa-np.sum(dif*ab,1)*abac)/den
 best=np.full(len(T),np.inf);ok=(u>=0)&(v>=0)&(u+v<=1);best[ok]=np.linalg.norm(projection[ok]-x,axis=1);Q=projection.copy()
 weights=np.c_[1-u-v,u,v]
 for i,k in [(0,1),(1,2),(2,0)]:
  a,b=T[:,i],T[:,k];e=b-a;s=np.clip(np.sum((x-a)*e,1)/np.sum(e*e,1),0,1);y=a+s[:,None]*e
  dist=np.linalg.norm(y-x,axis=1);mask=dist<best;Q[mask]=y[mask];best[mask]=dist[mask];weights[mask]=0;weights[mask,i]=1-s[mask];weights[mask,k]=s[mask]
 k=int(np.argmin(best));return k,Q[k],n[k],float(best[k]),weights[k]
def winding(x,T):
 a,b,c=(T-x).transpose(1,0,2);la,lb,lc=np.linalg.norm([a,b,c],axis=2)
 num=np.einsum('ij,ij->i',a,np.cross(b,c));den=la*lb*lc+np.einsum('ij,ij->i',a,b)*lc+np.einsum('ij,ij->i',b,c)*la+np.einsum('ij,ij->i',c,a)*lb
 return float(2*np.arctan2(num,den).sum()/(4*np.pi))
def dump(path,x):
 Path(path).write_text(json.dumps(x,separators=(',',':'))+'\n')
def main():
 fixed=D/'willow-segmented-G42-fixed-pigment.glb';assert sha(fixed)=='fd2dfacac69e3cb29b8532e091996c7400c115a7d0a42eeb9a94af9a9c1eb646'
 j,b=read_glb(fixed);child='U3 right underlayer';parent='R1 right outer wave';p,f=arrays(j,b,child);q,g=arrays(j,b,parent);T=q[g]
 source=D/'groom-G42.json';assert sha(source)=='435bfd02ec74e342db8d3ebb242e61aed1f3566cdc074ee3ec5162e8bd7271d7'
 data=json.loads(source.read_text());mes={x['name']:x for x in data['meshes']};c=mes[child];r=mes[parent]
 assert c['around']==12 and c['rings']==22 and np.array_equal(np.asarray(c['P'],np.float32).astype(float),p) and np.array_equal(f,np.asarray(c['F'],int).reshape(-1,3))
 assert np.array_equal(np.asarray(r['P'],np.float32).astype(float),q)
 centre=p[1:13].mean(0);idx,anchor,normal,ring_distance,bary=closest(centre,T)
 assert normal[2]>0 and idx in range(788,798)
 assert abs(winding(p[0],T))<1e-5 and all(abs(winding(z,T))<1e-5 for z in p[1:13])
 assert float(np.dot(centre-anchor,normal))>0
 root=anchor+normal*5e-6;assert np.linalg.norm(root-p[0])<=.025
 c['P'][0]=root.tolist();c['root']=root.tolist()
 data['schema']='willow-segmented-groom.v42-root-seat';data['design']+=' Single U3 first-fan root reseated to the anterior side of R1, fixed 5um clearance from the nearest actual parent facet point; all other positions, connectivity and colours unchanged.'
 out=D/'groom-G43.json';dump(out,data)
 authored=json.loads((D/'groom-G42-authoring.json').read_text())
 a=next(x for x in authored['parts'] if x['name']==child);a['root_m']=root.tolist()
 meta={'parent':parent,'facet':idx,'facet_indices':g[idx].tolist(),'barycentric':bary.tolist(),'anchor_m':anchor.tolist(),'normal':normal.tolist(),'fixed_clearance_m':5e-6,'old_root_m':p[0].tolist(),'new_root_m':root.tolist(),'root_delta_mm':float(np.linalg.norm(root-p[0])*1000),'old_root_surface_gap_mm':closest(p[0],T)[3]*1000,'new_root_float32_surface_gap_mm':closest(root.astype(np.float32).astype(float),T)[3]*1000,'new_root_float32_winding':winding(root.astype(np.float32).astype(float),T),'first_ring_centroid_m':centre.tolist(),'first_ring_centroid_gap_mm':ring_distance*1000,'fixed_other_positions':len(p)-1}
 a['root_seating']=meta;authored['source']=data['design'];dump(D/'groom-G43-authoring.json',authored)
 (D/'build-receipt.json').write_text(json.dumps({'source_sha':sha(source),'source_fixed_glb_sha':sha(fixed),'candidate_source_sha':sha(out),'actual_parent_contact':meta},indent=2)+'\n')
 print(meta)
if __name__=='__main__':main()
